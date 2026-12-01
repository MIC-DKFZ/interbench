"""SAM-Med3D wrapper — 3D, patch-based inference with resampling.

Follows the upstream SAM-Med3D inference (``utils/infer_utils.py``):

* Axis order: upstream loads the image with TorchIO and applies ``tio.ToCanonical()``
  (``data_preprocess`` L261-263), i.e. the network sees the RAS array in (X, Y, Z)
  order, and clicks are ``torch.argwhere`` indices into that array
  (``random_sample_next_click`` L43-51, fed straight to ``prompt_encoder`` L145-152).
  The canonical (Z, Y, X) image is therefore transposed to (X, Y, Z) (spacing
  reversed), clicks are mapped (z, y, x) -> (x, y, z), and the prediction is
  transposed back to (Z, Y, X).  The low-res logits passed between steps stay in
  model (X, Y, Z) space, as upstream (``prev_low_res_mask``, L161).
* The volume is resampled to 1.5 mm isotropic spacing.  A 128³ crop is fixed at the
  first click and z-normalized on its foreground (``data_preprocess``:
  ``tio.ZNormalization(masking_method=lambda x: x > 0)``, L267); there is no
  intensity clipping (``data_preprocess`` L257-270, no clipping transform).
* Clicks outside the crop are dropped (fallback: one positive click at their mean).
* Threshold: ``sigmoid(logits) > 0.5``, i.e. ``logits > 0`` (``sam_model_infer``
  L177-179).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt


def _resample_volume(
    data: np.ndarray, old_spacing: np.ndarray, new_spacing: np.ndarray, is_seg: bool = False
) -> np.ndarray:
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
    resample_spacing = (1.5, 1.5, 1.5)
    _patch_size = 128

    def _load_model(self) -> None:
        from interbench.models.upstream import load

        (build_sam3D,) = load("sammed3d", "segment_anything.build_sam3D")
        model = build_sam3D.build_sam3D_vit_b_ori(checkpoint=None)
        if self.checkpoint_path is not None:
            state = torch.load(
                str(self.checkpoint_path), map_location=self.device, weights_only=False
            )
            model.load_state_dict(state["model_state_dict"])
        self.model = model.to(self.device).eval()

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        # Canonical (Z, Y, X) -> RAS (X, Y, Z), the array order TorchIO's ToCanonical gives
        image = np.ascontiguousarray(np.asarray(image).transpose(2, 1, 0))
        spacing = np.asarray(spacing, dtype=float)[::-1].copy()
        self._orig_shape = image.shape  # (X, Y, Z); predict() transposes back
        self._spacing = spacing
        # Resample to target isotropic spacing (no percentile clip)
        self._img = _resample_volume(image, spacing, self._target_spacing)
        self._resampled_shape = self._img.shape
        self._lo, self._hi = float(self._img.min()), float(self._img.max())  # debug viewer only
        # Reset cached patch state for interactive refinement
        self._cached_emb = None

    def _resample_coords(self, coords: np.ndarray) -> np.ndarray:
        """Transform voxel coords from original spacing to resampled spacing."""
        scale = self._spacing / self._target_spacing
        return np.round(coords * scale).astype(int)

    def _setup_patch(self, center: np.ndarray) -> None:
        """Crop, z-normalise, encode a 128³ patch and cache the result."""
        ps = self._patch_size
        half = ps // 2
        vol_shape = np.array(self._resampled_shape)

        crop_start = center - half
        crop_end = crop_start + ps

        self._pad_before = np.maximum(-crop_start, 0)
        self._pad_after = np.maximum(crop_end - vol_shape, 0)
        self._crop_start = np.maximum(crop_start, 0)
        self._crop_end = np.minimum(crop_end, vol_shape)

        patch = self._img[
            self._crop_start[0] : self._crop_end[0],
            self._crop_start[1] : self._crop_end[1],
            self._crop_start[2] : self._crop_end[2],
        ]
        if np.any(self._pad_before > 0) or np.any(self._pad_after > 0):
            patch = np.pad(
                patch,
                list(zip(self._pad_before, self._pad_after)),
                mode="constant",
                constant_values=0,
            )

        # Z-normalize (foreground-aware, matching original SAM-Med3D)
        mask_fg = patch > 0
        if mask_fg.any():
            mean, std = patch[mask_fg].mean(), patch[mask_fg].std()
            patch = (patch - mean) / max(std, 1e-8)
        else:
            patch = (patch - patch.mean()) / max(patch.std(), 1e-8)

        patch_t = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0).to(self.device)
        self._cached_emb = self.model.image_encoder(patch_t)
        self._point_offset = self._pad_before - self._crop_start

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, np.ndarray | None]:
        if not prompt.has_points:
            return np.zeros(self._orig_shape[::-1], dtype=np.uint8), None

        # Clicks (z, y, x) -> model (x, y, z); prompt.mask (previous low-res logits) is
        # already in model space.
        coords = self._resample_coords(np.asarray(prompt.points)[:, ::-1].copy())
        labels = prompt.point_labels.copy()
        ps = self._patch_size
        is_first = self._cached_emb is None

        # First call: compute & cache the 128³ crop and image embedding.
        # Subsequent interactive calls reuse the same patch so that the
        # low-res logit mask stays spatially aligned.
        if is_first:
            center = coords.mean(axis=0).round().astype(int)
            self._setup_patch(center)

        # ---- Transform ALL points into patch coords; keep those inside ----
        local_coords = coords + self._point_offset
        valid = np.all((local_coords >= 0) & (local_coords < ps), axis=1)
        if valid.any():
            sel_coords = local_coords[valid]
            sel_labels = labels[valid]
        else:
            sel_coords = np.clip(
                local_coords.mean(axis=0, keepdims=True).round().astype(int),
                0,
                ps - 1,
            )
            sel_labels = np.array([1])

        batch_pts = torch.from_numpy(sel_coords).float().unsqueeze(0).to(self.device)
        batch_lbl = torch.from_numpy(sel_labels).long().unsqueeze(0).to(self.device)

        # Low-res logits from previous iteration or zeros
        lr_shape = [ps // 4] * 3
        if not is_first and prompt.mask is not None and isinstance(prompt.mask, np.ndarray):
            low_res = (
                torch.from_numpy(prompt.mask).float().unsqueeze(0).unsqueeze(0).to(self.device)
            )
        else:
            low_res = torch.zeros(1, 1, *lr_shape, device=self.device)

        sparse, dense = self.model.prompt_encoder(
            points=[batch_pts, batch_lbl],
            boxes=None,
            masks=low_res,
        )
        lr_logits, _ = self.model.mask_decoder(
            image_embeddings=self._cached_emb,
            image_pe=self.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )

        # Upsample to patch size and threshold: sigmoid(logits) > 0.5  <=>  logits > 0
        logits = F.interpolate(lr_logits, size=(ps, ps, ps), mode="trilinear", align_corners=False)
        seg_patch = (logits.squeeze().cpu().numpy() > 0.0).astype(np.uint8)

        # Undo padding
        if np.any(self._pad_before > 0) or np.any(self._pad_after > 0):
            slices = tuple(
                slice(pb, ps - pa if pa > 0 else ps)
                for pb, pa in zip(self._pad_before, self._pad_after)
            )
            seg_patch = seg_patch[slices]

        # Place into full resampled volume
        seg_full = np.zeros(self._resampled_shape, dtype=np.uint8)
        seg_full[
            self._crop_start[0] : self._crop_end[0],
            self._crop_start[1] : self._crop_end[1],
            self._crop_start[2] : self._crop_end[2],
        ] = seg_patch

        # Quick local debug viewer: uncomment when needed.
        # self._debug_napari(
        #     coords=coords,
        #     labels=labels,
        #     seg_resampled=seg_full,
        #     lr_logits=lr_logits.detach().cpu().numpy(),
        #     crop_start=self._crop_start,
        #     crop_end=self._crop_end,
        #     pad_before=self._pad_before,
        #     pad_after=self._pad_after,
        # )

        # Resample back to original shape, (X, Y, Z) -> canonical (Z, Y, X)
        seg = _resample_to_shape(seg_full, self._orig_shape, is_seg=True).astype(np.uint8)
        return (
            np.ascontiguousarray(seg.transpose(2, 1, 0)),
            lr_logits.detach().cpu().squeeze().numpy(),
        )

    def _debug_napari(
        self,
        *,
        coords: np.ndarray,
        labels: np.ndarray,
        seg_resampled: np.ndarray,
        lr_logits: np.ndarray | torch.Tensor | None,
        crop_start: np.ndarray,
        crop_end: np.ndarray,
        pad_before: np.ndarray,
        pad_after: np.ndarray,
    ) -> None:
        """Open a quick napari viewer with resampled image, prompts, and prediction."""
        try:
            import napari  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "napari is required for debug visualization. Install with `pip install napari pyqt5`."
            ) from exc

        viewer = napari.Viewer(title="interbench.sammed3d debug")
        viewer.add_image(
            self._img.astype(np.float32),
            name="image_resampled",
            colormap="gray",
            contrast_limits=(self._lo, self._hi),
        )
        viewer.add_labels(seg_resampled.astype(np.uint8), name="seg_resampled")

        pts = np.asarray(coords, dtype=float)
        lbs = np.asarray(labels, dtype=int)
        if pts.size > 0:
            fg = pts[lbs == 1]
            bg = pts[lbs == 0]
            if len(fg) > 0:
                viewer.add_points(fg, name="points_fg", size=8, face_color="lime")
            if len(bg) > 0:
                viewer.add_points(bg, name="points_bg", size=8, face_color="red")

        if lr_logits is not None:
            logits_t = torch.as_tensor(lr_logits, dtype=torch.float32)
            if logits_t.ndim == 3:
                logits_t = logits_t[None, None]
            elif logits_t.ndim != 5:
                raise ValueError("Expected lr_logits with 3 or 5 dims for debug visualization.")

            patch_prob = (
                torch.sigmoid(
                    F.interpolate(
                        logits_t,
                        size=(self._patch_size, self._patch_size, self._patch_size),
                        mode="trilinear",
                        align_corners=False,
                    )
                )
                .squeeze()
                .cpu()
                .numpy()
            )

            if np.any((pad_before > 0) | (pad_after > 0)):
                slices = tuple(
                    slice(int(pb), self._patch_size - int(pa) if int(pa) > 0 else self._patch_size)
                    for pb, pa in zip(pad_before, pad_after)
                )
                patch_prob = patch_prob[slices]

            prob_full = np.zeros(self._resampled_shape, dtype=np.float32)
            z0, y0, x0 = (int(v) for v in crop_start)
            z1, y1, x1 = (int(v) for v in crop_end)
            prob_full[z0:z1, y0:y1, x0:x1] = patch_prob.astype(np.float32)
            viewer.add_image(
                prob_full,
                name="pred_prob",
                colormap="magma",
                opacity=0.45,
                contrast_limits=(0.0, 1.0),
            )

        if pts.size > 0:
            viewer.dims.set_point(0, int(np.clip(pts[0, 0], 0, self._resampled_shape[0] - 1)))
        napari.run()
