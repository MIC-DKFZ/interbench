"""MedSAM wrapper — 2D, slice-by-slice, box-only inference.

Intensity preprocessing follows the official MedSAM CT/MR data preparation
``pre_CT_MR.py`` (bowang-lab/MedSAM, main):

* CT (``is_ct(self.modality)``): the whole volume is clipped to the soft-tissue window
  WL 40 / WW 400 = [-160, 240] HU, min-max scaled to [0, 255] and cast to uint8
  (``pre_CT_MR.py`` L48-49, L97-105, L118).
* Non-CT: the volume is clipped to the 0.5/99.5 percentiles of its voxels > 0, min-max
  scaled to [0, 255], the originally zero voxels are reset to 0 and the result is cast
  to uint8 (``pre_CT_MR.py`` L106-118).  If the volume has no voxel > 0 (upstream would
  fail), the percentiles of all voxels are used.
* Per slice: 3-channel, ``skimage.transform.resize`` of the uint8 slice to 1024x1024
  (``order=3, preserve_range=True, mode="constant", anti_aliasing=True``), then min-max
  to [0, 1] (``pre_CT_MR.py`` L137-147, the preprocessing of the training data;
  ``MedSAM_Inference.py`` L121-126 does the same with skimage's default ``mode`` and an
  extra uint8 cast after the resize).

Decoding follows upstream ``MedSAM_Inference.py`` ``medsam_inference`` (L44-70): one box
per slice, ``multimask_output=False``, sigmoid, bilinear upsampling, threshold 0.5.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from interbench.models.base import InteractiveModel, is_ct
from interbench.models.prompt_checks import check_prompt
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

# pre_CT_MR.py L48-49
WINDOW_LEVEL = 40
WINDOW_WIDTH = 400


def _minmax_255(x: np.ndarray) -> np.ndarray:
    return (x - np.min(x)) / max(float(np.max(x) - np.min(x)), 1e-8) * 255.0


def preprocess_volume_medsam(image: np.ndarray, ct: bool) -> np.ndarray:
    """Official MedSAM volume preprocessing (``pre_CT_MR.py`` L97-118) -> uint8 volume."""
    image = np.asarray(image, dtype=np.float32)
    if ct:
        lower_bound = WINDOW_LEVEL - WINDOW_WIDTH / 2
        upper_bound = WINDOW_LEVEL + WINDOW_WIDTH / 2
        image_pre = _minmax_255(np.clip(image, lower_bound, upper_bound))
    else:
        fg = image[image > 0]
        if fg.size == 0:
            fg = image.ravel()
        lower_bound, upper_bound = np.percentile(fg, 0.5), np.percentile(fg, 99.5)
        image_pre = _minmax_255(np.clip(image, lower_bound, upper_bound))
        image_pre[image == 0] = 0
    return np.uint8(image_pre)


@register_model
class MedSAMModel(InteractiveModel):
    name = "medsam"
    dim = 2
    supported_prompt_types = {"boxes"}

    def _load_model(self) -> None:
        from interbench.models.upstream import load

        (segment_anything,) = load("medsam", "segment_anything")  # MedSAM's copy of segment_anything
        self.model = segment_anything.sam_model_registry["vit_b"](checkpoint=str(self.checkpoint_path))
        self.model = self.model.to(self.device).eval()

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._shape = image.shape
        self._embeddings: dict[int, torch.Tensor] = {}
        self._img_u8 = preprocess_volume_medsam(image, is_ct(self.modality))

    def _slice_1024(self, s: int) -> torch.Tensor:
        from skimage import transform

        img_3c = np.repeat(self._img_u8[s][:, :, None], 3, axis=-1)
        img_1024 = transform.resize(
            img_3c,
            (1024, 1024),
            order=3,
            preserve_range=True,
            mode="constant",
            anti_aliasing=True,
        )
        img_1024 = (img_1024 - img_1024.min()) / np.clip(
            img_1024.max() - img_1024.min(), a_min=1e-8, a_max=None
        )
        return torch.from_numpy(img_1024.transpose(2, 0, 1)[None]).float().to(self.device)

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        check_prompt(self, prompt, multi_slice_boxes=False)
        D, H, W = self._shape
        seg = np.zeros((D, H, W), dtype=np.uint8)
        if not prompt.has_boxes:
            return seg, None

        for s in prompt.slices_with_prompts():
            slice_boxes = []
            for box in np.asarray(prompt.boxes):
                if box[0, 0] != box[0, 1]:
                    continue
                if int(box[0, 0]) != s:
                    continue
                slice_boxes.append(box)

            if not slice_boxes:
                continue

            # One box per slice: the newest box on this slice.
            box = np.asarray(slice_boxes[-1], dtype=float)

            # ---- encode ----
            if s not in self._embeddings:
                self._embeddings[s] = self.model.image_encoder(self._slice_1024(int(s))).cpu()
            emb = self._embeddings[s].to(self.device)

            # ---- box prompt ----
            jmin, jmax = box[1]
            kmin, kmax = box[2]
            box_jk = np.array([jmin, kmin, jmax, kmax], dtype=float)
            # box: (jmin, kmin, jmax, kmax) -> scale to 1024
            box_scaled = box_jk / np.array([H, W, H, W]) * 1024
            # MedSAM expects (x1, y1, x2, y2) = (kmin, jmin, kmax, jmax)
            box_1024 = np.array([box_scaled[1], box_scaled[0], box_scaled[3], box_scaled[2]])
            box_t = torch.from_numpy(box_1024).float().unsqueeze(0).unsqueeze(0).to(self.device)

            sparse, dense = self.model.prompt_encoder(points=None, boxes=box_t, masks=None)
            low_res, _ = self.model.mask_decoder(
                image_embeddings=emb,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            mask = torch.sigmoid(low_res)
            mask = F.interpolate(mask, (H, W), mode="bilinear", align_corners=False)
            seg[s] = (mask.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        return seg, None
