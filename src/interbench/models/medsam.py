"""MedSAM wrapper — 2D, slice-by-slice, box-only inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.types import Prompt


@register_model
class MedSAMModel(InteractiveModel):
    name = "medsam"
    dim = 2
    supported_prompt_types = {"boxes_2d"}

    def _load_model(self) -> None:
        from MedSAM_segment_anything import sam_model_registry

        self.model = sam_model_registry["vit_b"](checkpoint=str(self.checkpoint_path))
        self.model = self.model.to(self.device).eval()

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image
        self._shape = image.shape
        self._embeddings: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        D, H, W = self._shape
        seg = np.zeros((D, H, W), dtype=np.uint8)
        if not prompt.has_boxes_2d:
            return seg

        for s, box in prompt.boxes_2d.items():
            # ---- preprocess slice ----
            sl = self._img[s].copy()
            fg = sl[sl > 0]
            if len(fg) == 0:
                continue
            lo, hi = np.percentile(fg, 0.5), np.percentile(fg, 99.5)
            sl = np.clip(sl, lo, hi)
            sl_rgb = np.repeat(sl[..., np.newaxis], 3, axis=2)
            sl_resized = cv2.resize(sl_rgb, (1024, 1024), interpolation=cv2.INTER_CUBIC)
            sl_resized = (sl_resized - sl_resized.min()) / np.clip(sl_resized.max() - sl_resized.min(), 1e-8, None)
            sl_t = torch.from_numpy(sl_resized.transpose(2, 0, 1)[None]).float().to(self.device)

            # ---- encode ----
            if s not in self._embeddings:
                self._embeddings[s] = self.model.image_encoder(sl_t).cpu()
            emb = self._embeddings[s].to(self.device)

            # ---- box prompt ----
            # box: (jmin, kmin, jmax, kmax) → scale to 1024
            box_scaled = box.astype(float) / np.array([H, W, H, W]) * 1024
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
