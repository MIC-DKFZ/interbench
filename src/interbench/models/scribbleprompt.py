"""ScribblePrompt-UNet wrapper — 2D, slice-by-slice inference.

Preprocessing: per-slice min-max normalisation to [0, 1] and bilinear resize to 128x128.
Click and box coordinates scaled to 128x128 are truncated to integers, as in upstream
``scribbleprompt/models/unet.py`` ``rescale_inputs`` (``coords.reshape(1, -1, 4).int()``).

The previous prediction is fed back as **logits**: the model is called with
``return_logits=True`` and the raw 128x128 logits are returned as the next step's
``mask_input``.  Upstream: ScribblePrompt ``README.md`` ("For ScribblePrompt-UNet,
`mask_input` should be the logits from the previous prediction."),
``scribbleprompt/models/unet.py`` ``ScribblePromptUNet.predict`` docstring (``mask_input:
... logits of previous prediction``) and the demo ``app.py`` ``Predictor.predict`` (returns
``yhat`` logits as ``low_res_mask``, which is passed back as ``mask_input``).  The
segmentation is the sigmoid, bilinearly upsampled to the slice size and thresholded at 0.5
(``app.py`` ``Predictor.predict``: ``mask = torch.sigmoid(yhat)``;
``F.interpolate(mask, size=original_shape, mode='bilinear')``).
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt


@register_model
class ScribblePromptModel(InteractiveModel):
    name = "scribbleprompt"
    dim = 2
    supported_prompt_types = {"points", "boxes"}
    _image_size = 128

    def _load_model(self) -> None:
        from scribbleprompt import ScribblePromptUNet

        ScribblePromptUNet.weights = {"v1": self.checkpoint_path}

        self.model = ScribblePromptUNet(device=self.device)

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image
        self._shape = image.shape

    def _scale_coords(self, jk: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
        oh, ow = orig_hw
        ns = self._image_size
        c = jk.copy().astype(float)
        c[..., 0] *= ns / oh
        c[..., 1] *= ns / ow
        return c

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, dict]:
        D, H, W = self._shape
        ns = self._image_size
        orig_hw = (H, W)
        seg = np.zeros((D, H, W), dtype=np.uint8)
        slices = prompt.slices_with_prompts()
        mask_dict = prompt.mask if isinstance(prompt.mask, dict) else {}
        slice_logits: dict[int, torch.Tensor] = {}

        for s in slices:
            # ---- preprocess slice ----
            sl = self._img[s].astype(np.float32)
            sl_range = sl.max() - sl.min()
            sl_norm = (sl - sl.min()) / max(sl_range, 1e-10)
            sl_t = torch.from_numpy(sl_norm).to(self.device)
            sl_t = F.interpolate(sl_t[None, None], size=(ns, ns), mode="bilinear")[0, 0]

            # ---- prompts ----
            pt_coords = None
            pt_labels = None
            box_arg = None

            if prompt.has_points:
                mask = prompt.points[:, 0].astype(int) == s
                if mask.any():
                    jk = prompt.points[mask][:, 1:3]
                    jk_scaled = self._scale_coords(jk, orig_hw).astype(np.int16)
                    # ScribblePrompt expects (x, y) = (k, j)
                    xy = jk_scaled[:, ::-1].copy()
                    pt_coords = torch.as_tensor(xy, dtype=torch.int16, device=self.device)[None]
                    pt_labels = torch.as_tensor(
                        prompt.point_labels[mask], dtype=torch.int, device=self.device
                    )[None]

            if prompt.has_boxes:
                slice_boxes = []
                for box in np.asarray(prompt.boxes):
                    if box[0, 0] != box[0, 1]:
                        continue
                    if int(box[0, 0]) != s:
                        continue
                    slice_boxes.append(box)

                if slice_boxes:
                    # One box per slice: the newest box on this slice.
                    box = np.asarray(slice_boxes[-1], dtype=float)
                    jmin, jmax = box[1]
                    kmin, kmax = box[2]
                    corners = np.array([[jmin, kmin], [jmax, kmax]], dtype=float)
                    # Truncate like upstream rescale_inputs (.int())
                    corners_scaled = np.trunc(self._scale_coords(corners, orig_hw))
                    # (x1, y1, x2, y2) = (kmin, jmin, kmax, jmax)
                    box_arr = np.array(
                        [
                            corners_scaled[0, 1],
                            corners_scaled[0, 0],
                            corners_scaled[1, 1],
                            corners_scaled[1, 0],
                        ]
                    )
                    box_arg = torch.as_tensor(box_arr, dtype=torch.int16, device=self.device)[
                        None, None
                    ]

            if pt_coords is None and box_arg is None:
                continue

            mask_input = None
            if s in mask_dict:
                mask_input = torch.from_numpy(mask_dict[s]).to(self.device).float()
                if mask_input.ndim == 2:
                    mask_input = mask_input[None, None]
            points_tuple = (pt_coords, pt_labels) if pt_coords is not None else (None, None)
            yhat = self.model.predict(
                sl_t[None, None],  # (B, 1, H, W)
                points_tuple[0],  # (B, N, 2) or None
                points_tuple[1],  # (B, N) or None
                None,  # scribbles
                box_arg,  # (B, M, 4) or None
                mask_input,  # (B, 1, H, W) logits or None
                return_logits=True,
            )
            slice_logits[s] = yhat.detach()

            mask_orig = F.interpolate(torch.sigmoid(yhat), orig_hw, mode="bilinear")
            seg[s] = (mask_orig.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        logits = {k: v.squeeze().cpu().numpy() for k, v in slice_logits.items()}
        # Quick local debug viewer: uncomment when needed.
        # self._debug_napari(prompt=prompt, seg=seg, logits=logits)
        return seg, logits

    def _debug_napari(self, prompt: Prompt, seg: np.ndarray, logits: dict[int, np.ndarray]) -> None:
        """Open a quick napari viewer with image, prompts, and prediction."""
        try:
            import napari  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "napari is required for debug visualization. Install with `pip install napari pyqt5`."
            ) from exc

        D, H, W = self._shape
        viewer = napari.Viewer(title="interbench.sam debug")
        viewer.add_image(self._img.astype(np.float32), name="image", colormap="gray")
        viewer.add_labels(seg.astype(np.uint8), name="seg")

        if prompt.has_points and prompt.point_labels is not None:
            pts = prompt.points.astype(float)
            labels = prompt.point_labels.astype(int)
            fg = pts[labels == 1]
            bg = pts[labels == 0]
            if len(fg) > 0:
                viewer.add_points(fg, name="points_fg", ndim=3, size=8, face_color="lime")
            if len(bg) > 0:
                viewer.add_points(bg, name="points_bg", ndim=3, size=8, face_color="red")

        if prompt.has_boxes:
            polys = []
            for box in np.asarray(prompt.boxes, dtype=float):
                if box[0, 0] != box[0, 1]:
                    continue
                s = int(box[0, 0])
                jmin, jmax = box[1]
                kmin, kmax = box[2]
                polys.append(
                    np.array(
                        [
                            [s, jmin, kmin],
                            [s, jmin, kmax],
                            [s, jmax, kmax],
                            [s, jmax, kmin],
                        ],
                        dtype=float,
                    )
                )
            if polys:
                viewer.add_shapes(
                    polys,
                    shape_type="polygon",
                    name="boxes_2d",
                    edge_color="yellow",
                    face_color="transparent",
                    edge_width=2,
                )

        if logits:
            prob = np.zeros((D, H, W), dtype=np.float32)
            for s, low_res_logits in logits.items():
                lr_t = torch.sigmoid(torch.as_tensor(low_res_logits, dtype=torch.float32))[None, None]
                prob[s] = (
                    F.interpolate(
                        lr_t,
                        size=(H, W),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .squeeze()
                    .cpu()
                    .numpy()
                )
            viewer.add_image(
                prob,
                name="pred_prob",
                colormap="magma",
                opacity=0.45,
                contrast_limits=(0.0, 1.0),
            )

        slices = prompt.slices_with_prompts()
        if len(slices) > 0:
            viewer.dims.set_point(0, int(slices[0]))

        napari.run()
