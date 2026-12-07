"""SAM 3 Video wrapper — 3D segmentation via the SAM 3 tracker's video propagation.

The slices of a volume are the frames of a video.  Prompts (points / boxes) are set
on single slices and the SAM 3 tracker propagates the mask through the volume.  This
is the SAM 3 counterpart of ``sam2video`` and follows its inference scheme:

* every ``predict`` starts from fresh tracker sessions and adds all prompts
  accumulated so far (no state is kept between refinement steps);
* one session is propagated forward and one backward from the first prompted
  slice, the two masks are OR-ed.

Backend: ``transformers.Sam3TrackerVideoModel`` (tracker weights of the SAM 3
checkpoint; text / concept prompts are not used).  Weights: see ``sam3``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from interbench.models.base import InteractiveModel
from interbench.models.prompt_checks import check_prompt
from interbench.models.registry import register_model
from interbench.models.sam3 import encode_prompts, preprocess_slice, sam3_source, to_uint8
from interbench.prompts.prompt_types import Prompt

# Above this number of slices the frames are stored on the CPU (video_storage_device) to save VRAM.
_MAX_FRAMES_ON_GPU = 600
_OBJ_ID = 1


@register_model
class SAM3VideoModel(InteractiveModel):
    """SAM 3 tracker with video propagation through the slices."""

    name = "sam3video"
    dim = 3
    supported_prompt_types = {"points", "boxes"}

    def _load_model(self) -> None:
        from transformers import Sam3TrackerVideoModel

        self.model = (
            Sam3TrackerVideoModel.from_pretrained(sam3_source(self.checkpoint_path))
            .to(self.device)
            .eval()
        )
        self._size = int(self.model.prompt_encoder.input_image_size)

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._shape = image.shape
        lo, hi = np.percentile(image, 0.5), np.percentile(image, 99.5)
        volume = to_uint8(image, lo, hi)
        frames = torch.stack([preprocess_slice(sl, self._size) for sl in volume])
        self._frame_device = self.device if len(frames) < _MAX_FRAMES_ON_GPU else "cpu"
        self._frames = frames.to(self._frame_device)

    # ------------------------------------------------------------------ #
    # Prompts
    # ------------------------------------------------------------------ #

    def _frame_prompts(self, prompt: Prompt) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """slice -> (point coordinates, labels) in model coordinates."""
        _, H, W = self._shape
        boxes: dict[int, np.ndarray] = {}
        if prompt.has_boxes:
            for box in np.asarray(prompt.boxes, dtype=float):
                (i_min, i_max), (j_min, j_max), (k_min, k_max) = box
                for s in range(int(i_min), int(i_max) + 1):
                    boxes[s] = np.array([[k_min, j_min, k_max, j_max]])  # (x0, y0, x1, y1)

        slices = set(boxes)
        if prompt.has_points:
            slices.update(prompt.points[:, 0].astype(int).tolist())

        out = {}
        for s in sorted(slices):
            points = labels = None
            if prompt.has_points:
                on_slice = prompt.points[:, 0].astype(int) == s
                if on_slice.any():
                    # Interbench (j, k) -> SAM (x, y) = (k, j)
                    points = prompt.points[on_slice][:, 1:3].astype(float)[:, ::-1].copy()
                    labels = prompt.point_labels[on_slice].astype(int)
            out[int(s)] = encode_prompts(points, labels, boxes.get(s), (H, W), self._size, self.device)
        return out

    def _new_session(self, frame_prompts: dict[int, tuple[torch.Tensor, torch.Tensor]]):
        """A tracker session with every prompted slice as conditioning frame."""
        from transformers import Sam3TrackerVideoInferenceSession

        _, H, W = self._shape
        session = Sam3TrackerVideoInferenceSession(
            video=self._frames,
            video_height=H,
            video_width=W,
            inference_device=self.device,
            inference_state_device=self.device,
            video_storage_device=self._frame_device,
            dtype=self._frames.dtype,
        )
        obj_idx = session.obj_id_to_idx(_OBJ_ID)
        for s, (coords, labels) in frame_prompts.items():
            session.add_point_inputs(obj_idx, s, {"point_coords": coords, "point_labels": labels})
            # Segment the slice from its prompts right away: the session marks the
            # object's inputs as consumed after one frame.
            session.obj_with_new_inputs = [_OBJ_ID]
            self.model(inference_session=session, frame_idx=s)
        return session

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        check_prompt(self, prompt)
        D, H, W = self._shape
        seg = np.zeros((D, H, W), dtype=np.uint8)
        frame_prompts = self._frame_prompts(prompt)
        if not frame_prompts:
            return seg, None

        for reverse in (False, True):
            session = self._new_session(frame_prompts)
            for out in self.model.propagate_in_video_iterator(session, reverse=reverse):
                # pred_masks: (objects, 1, h, w) low-res logits
                mask = F.interpolate(
                    out.pred_masks[:1].float(), (H, W), mode="bilinear", align_corners=False
                )
                seg[out.frame_idx] |= (mask[0, 0] > 0.0).cpu().numpy().astype(np.uint8)
            del session

        return seg, None
