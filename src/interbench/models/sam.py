"""SAM (Segment Anything) wrapper — 2D, slice-by-slice inference."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import resize, to_pil_image

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.types import Prompt


class _ResizeLongestSide:
    """Re-implementation of SAM's ``ResizeLongestSide`` transform."""

    def __init__(self, target_length: int):
        self.target_length = target_length

    def _target_size(self, h: int, w: int) -> tuple[int, int]:
        scale = self.target_length / max(h, w)
        nh = int(h * scale + 0.5)
        nw = int(w * scale + 0.5)
        return nh, nw

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        target = self._target_size(image.shape[0], image.shape[1])
        return np.array(resize(to_pil_image(image), target))

    def apply_coords(self, coords_jk: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
        """Scale (j, k) coords from *orig_hw* to the resized space."""
        oh, ow = orig_hw
        nh, nw = self._target_size(oh, ow)
        coords = coords_jk.copy().astype(float)
        coords[..., 0] = coords[..., 0] * (nh / oh)
        coords[..., 1] = coords[..., 1] * (nw / ow)
        return coords


@register_model
class SAMModel(InteractiveModel):
    name = "sam"
    dim = 2
    supported_prompt_types = {"points", "boxes_2d"}

    def _load_model(self) -> None:
        from interbench.models.utils.SAMMed3D_segment_anything import sam_model_registry  # type: ignore

        args = Namespace()
        args.image_size = 1024
        args.sam_checkpoint = str(self.checkpoint_path)
        args.model_type = "vit_h"
        self.model = sam_model_registry["vit_h"](args).to(self.device)
        self.model.eval()
        self._resize = _ResizeLongestSide(self.model.image_encoder.img_size)
        self._pixel_mean = self.model.pixel_mean
        self._pixel_std = self.model.pixel_std

    # ------------------------------------------------------------------ #

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image  # (D, H, W) canonical
        self._shape = image.shape
        self._embeddings: dict[int, torch.Tensor] = {}
        # Global intensity clipping (0.5–99.5 percentile)
        lo, hi = np.percentile(image, 0.5), np.percentile(image, 99.5)
        self._img = np.clip(self._img, lo, hi)
        self._lo, self._hi = lo, hi

    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> np.ndarray:
        D, H, W = self._shape
        orig_hw = (H, W)
        seg = np.zeros((D, H, W), dtype=np.uint8)
        slices = prompt.slices_with_prompts()

        for s in slices:
            # ---- encode slice ----
            if s not in self._embeddings:
                sl = self._img[s]
                sl_norm = np.round((sl - self._lo) / (self._hi - self._lo + 1e-10) * 255).astype(np.uint8)
                sl_rgb = np.repeat(sl_norm[..., None], 3, axis=-1)
                sl_resized = self._resize.apply_image(sl_rgb)
                sl_t = torch.as_tensor(sl_resized, device=self.device).permute(2, 0, 1).contiguous()[None]
                input_size = tuple(sl_t.shape[-2:])
                sl_t = (sl_t - self._pixel_mean) / self._pixel_std
                pad_h = self.model.image_encoder.img_size - sl_t.shape[-2]
                pad_w = self.model.image_encoder.img_size - sl_t.shape[-1]
                sl_t = F.pad(sl_t, (0, pad_w, 0, pad_h))
                embedding = self.model.image_encoder(sl_t)
                self._embeddings[s] = embedding.cpu()
            else:
                embedding = self._embeddings[s].to(self.device)
                # need to get input_size; recompute
                nh, nw = self._resize._target_size(H, W)
                input_size = (nh, nw)

            # ---- build per-slice prompts ----
            pt_arg = None
            box_arg = None

            if prompt.has_points:
                mask = prompt.points[:, 0].astype(int) == s
                if mask.any():
                    jk = prompt.points[mask][:, 1:3].astype(float)  # (N, 2): j, k
                    jk_resized = self._resize.apply_coords(jk, orig_hw)
                    # SAM expects (x, y) = (k, j)
                    xy = jk_resized[:, ::-1].copy()
                    coords_t = torch.as_tensor(xy, dtype=torch.float, device=self.device)[None]
                    labels_t = torch.as_tensor(prompt.point_labels[mask], dtype=torch.int, device=self.device)[None]
                    pt_arg = (coords_t, labels_t)

            if prompt.has_boxes_2d and s in prompt.boxes_2d:
                box = prompt.boxes_2d[s]  # (jmin, kmin, jmax, kmax)
                # SAM boxes: (x1, y1, x2, y2) = (kmin, jmin, kmax, jmax)
                jk_pts = np.array([[box[0], box[1]], [box[2], box[3]]], dtype=float)
                jk_resized = self._resize.apply_coords(jk_pts, orig_hw)
                box_arr = np.array([jk_resized[0, 1], jk_resized[0, 0],
                                    jk_resized[1, 1], jk_resized[1, 0]])
                box_t = torch.as_tensor(box_arr, dtype=torch.float, device=self.device)[None, None]
                box_arg = box_t

            if pt_arg is None and box_arg is None:
                continue

            # ---- segment ----
            emb = self._embeddings[s].to(self.device) if s in self._embeddings else embedding
            sparse, dense = self.model.prompt_encoder(points=pt_arg, boxes=box_arg, masks=None)
            low_res, iou_pred = self.model.mask_decoder(
                image_embeddings=emb,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=True,
            )
            best_idx = iou_pred[0].argmax()
            best_mask = low_res[0, best_idx]

            # ---- upsample ----
            mask_full = F.interpolate(
                best_mask[None, None],
                (self.model.image_encoder.img_size, self.model.image_encoder.img_size),
                mode="bilinear", align_corners=False,
            )[..., :input_size[0], :input_size[1]]
            mask_orig = F.interpolate(mask_full, orig_hw, mode="bilinear", align_corners=False)
            seg[s] = (mask_orig.squeeze().cpu().numpy() > 0).astype(np.uint8)

        return seg
