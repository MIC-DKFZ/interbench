"""SAM-Med3D wrapper — 3D, patch-based inference with resampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.types import Prompt


def _resample_volume(data: np.ndarray, old_spacing: np.ndarray, new_spacing: np.ndarray,
                     is_seg: bool = False) -> np.ndarray:
    """Resample a 3D volume from *old_spacing* to *new_spacing*."""
    old_shape = np.array(data.shape)
    new_shape = np.round(old_shape * old_spacing / new_spacing).astype(int)
    new_shape = np.maximum(new_shape, 1)
    mode = "nearest" if is_seg else "trilinear"
    align = None if is_seg else False
    t = torch.from_numpy(data.astype(np.float32))[None, None]
    r = F.interpolate(t, size=tuple(new_shape), mode=mode, align_corners=align)
    return r[0, 0].numpy()


def _resample_to_shape(data: np.ndarray, target_shape: tuple, is_seg: bool = False) -> np.ndarray:
    mode = "nearest" if is_seg else "trilinear"
    align = None if is_seg else False
    t = torch.from_numpy(data.astype(np.float32))[None, None]
    r = F.interpolate(t, size=tuple(target_shape), mode=mode, align_corners=align)
    return r[0, 0].numpy()


@register_model
class SAMMed3DModel(InteractiveModel):
    name = "sammed3d"
    dim = 3
    supported_prompt_types = {"points"}
    _target_spacing = np.array([1.5, 1.5, 1.5])
    _patch_size = 128

    def _load_model(self) -> None:
        from SAMMed3D_segment_anything.build_sam3D import build_sam3D_vit_b_ori

        model = build_sam3D_vit_b_ori(checkpoint=None)
        if self.checkpoint_path is not None:
            state = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=False)
            model.load_state_dict(state["model_state_dict"])
        self.model = model.to(self.device).eval()

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._orig_shape = image.shape
        self._spacing = spacing
        # Resample to target isotropic spacing
        self._img = _resample_volume(image, spacing, self._target_spacing)
        self._resampled_shape = self._img.shape
        # Global clip
        lo, hi = np.percentile(self._img, 0.5), np.percentile(self._img, 99.5)
        self._img = np.clip(self._img, lo, hi)

    def _resample_coords(self, coords: np.ndarray) -> np.ndarray:
        """Transform voxel coords from original spacing to resampled spacing."""
        scale = self._spacing / self._target_spacing
        return np.round(coords * scale).astype(int)

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, np.ndarray | None]:
        if not prompt.has_points:
            return np.zeros(self._orig_shape, dtype=np.uint8), None

        coords = self._resample_coords(prompt.points.copy())
        labels = prompt.point_labels.copy()

        # ---- Crop 128³ patch centered on the centroid of the prompt points ----
        center = coords.mean(axis=0).round().astype(int)
        ps = self._patch_size
        half = ps // 2
        vol_shape = np.array(self._resampled_shape)

        # Compute crop and pad
        crop_start = center - half
        crop_end = crop_start + ps

        pad_before = np.maximum(-crop_start, 0)
        pad_after = np.maximum(crop_end - vol_shape, 0)
        crop_start_clamped = np.maximum(crop_start, 0)
        crop_end_clamped = np.minimum(crop_end, vol_shape)

        patch = self._img[
            crop_start_clamped[0]:crop_end_clamped[0],
            crop_start_clamped[1]:crop_end_clamped[1],
            crop_start_clamped[2]:crop_end_clamped[2],
        ]
        # Pad if needed
        if np.any(pad_before > 0) or np.any(pad_after > 0):
            patch = np.pad(patch, list(zip(pad_before, pad_after)), mode="constant", constant_values=0)

        # Z-normalize
        mask_fg = patch > 0
        if mask_fg.any():
            mean, std = patch[mask_fg].mean(), patch[mask_fg].std()
            patch = (patch - mean) / max(std, 1e-8)
        else:
            patch = (patch - patch.mean()) / max(patch.std(), 1e-8)

        patch_t = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0).to(self.device)
        img_emb = self.model.image_encoder(patch_t)

        # ---- Transform points into patch coordinates ----
        point_offset = pad_before - crop_start_clamped
        local_coords = coords + point_offset

        # Select first valid point within patch bounds
        valid = np.all((local_coords >= 0) & (local_coords < ps), axis=1)
        if valid.any():
            idx = np.where(valid)[0][0]
            sel_coords = local_coords[idx:idx + 1]
            sel_labels = labels[idx:idx + 1]
        else:
            # Fallback: use centroid
            sel_coords = np.clip(local_coords.mean(axis=0, keepdims=True).round().astype(int), 0, ps - 1)
            sel_labels = np.array([1])

        batch_pts = torch.from_numpy(sel_coords).float().unsqueeze(0).to(self.device)
        batch_lbl = torch.from_numpy(sel_labels).long().unsqueeze(0).to(self.device)

        # Low-res logits from previous iteration or zeros
        lr_shape = [ps // 4] * 3
        if prompt.mask is not None and isinstance(prompt.mask, np.ndarray):
            low_res = torch.from_numpy(prompt.mask).float().unsqueeze(0).unsqueeze(0).to(self.device)
        else:
            low_res = torch.zeros(1, 1, *lr_shape, device=self.device)

        sparse, dense = self.model.prompt_encoder(
            points=[batch_pts, batch_lbl], boxes=None, masks=low_res
        )
        lr_logits, _ = self.model.mask_decoder(
            image_embeddings=img_emb,
            image_pe=self.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )

        # Upsample to patch size and threshold
        logits = F.interpolate(lr_logits, size=(ps, ps, ps), mode="trilinear", align_corners=False)
        seg_patch = (logits.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        # Undo padding
        if np.any(pad_before > 0) or np.any(pad_after > 0):
            slices = tuple(
                slice(pb, ps - pa if pa > 0 else ps) for pb, pa in zip(pad_before, pad_after)
            )
            seg_patch = seg_patch[slices]

        # Place into full resampled volume
        seg_full = np.zeros(self._resampled_shape, dtype=np.uint8)
        seg_full[
            crop_start_clamped[0]:crop_end_clamped[0],
            crop_start_clamped[1]:crop_end_clamped[1],
            crop_start_clamped[2]:crop_end_clamped[2],
        ] = seg_patch

        # Resample back to original shape
        return _resample_to_shape(seg_full, self._orig_shape, is_seg=True).astype(np.uint8), lr_logits.detach().cpu().squeeze().numpy()
