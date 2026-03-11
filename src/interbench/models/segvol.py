"""SegVol wrapper — 3D volumetric inference with zoom-out / zoom-in strategy."""

from __future__ import annotations

import os
import sys
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.types import Prompt


def _foreground_normalize(volume: np.ndarray) -> np.ndarray:
    v = volume.flatten()
    thres = np.mean(v)
    fg = v[v > thres]
    lo = np.percentile(fg, 0.05)
    hi = np.percentile(fg, 99.95)
    mean, std = np.mean(fg), np.std(fg)
    out = np.clip(volume, lo, hi)
    return (out - mean) / max(std, 1e-8)


def _minmax_normalize(volume: np.ndarray) -> np.ndarray:
    volume = volume - volume.min()
    return volume / np.clip(volume.max(), 1e-8, None)


def _build_binary_points(coords: torch.Tensor, labels: torch.Tensor, shape: tuple) -> torch.Tensor:
    """Build a binary volume from point prompts."""
    vol = torch.zeros(shape)
    for c, l in zip(coords, labels):
        if l > 0:
            ci = c.round().long()
            ci = torch.clamp(ci, torch.zeros(3, dtype=torch.long), torch.tensor(shape, dtype=torch.long) - 1)
            vol[ci[0], ci[1], ci[2]] = 1
    return vol


def _build_binary_cube(box: torch.Tensor, shape: tuple) -> torch.Tensor:
    """Build a binary volume from a box prompt (6 values: x1 y1 z1 x2 y2 z2)."""
    vol = torch.zeros(shape)
    b = box.squeeze().round().long()
    b = torch.clamp(b, torch.zeros(6, dtype=torch.long), torch.tensor(list(shape) * 2, dtype=torch.long) - 1)
    vol[b[0]:b[3] + 1, b[1]:b[4] + 1, b[2]:b[5] + 1] = 1
    return vol


def _logits2roi(spatial_size: tuple, logits: torch.Tensor, margin: int = 10):
    """Get ROI coordinates from zoom-out logits."""
    pred = (torch.sigmoid(logits) > 0.5).long()
    if pred.sum() == 0:
        return None
    nz = torch.nonzero(pred)
    mins = nz.min(dim=0).values
    maxs = nz.max(dim=0).values
    d1, h1, w1 = max(mins[0].item() - margin, 0), max(mins[1].item() - margin, 0), max(mins[2].item() - margin, 0)
    d2, h2, w2 = (
        min(maxs[0].item() + margin, logits.shape[0] - 1),
        min(maxs[1].item() + margin, logits.shape[1] - 1),
        min(maxs[2].item() + margin, logits.shape[2] - 1),
    )
    return d1, h1, w1, d2, h2, w2


@register_model
class SegVolModel(InteractiveModel):
    name = "segvol"
    dim = 3
    supported_prompt_types = {"points", "boxes_3d"}
    _spatial_size = (32, 256, 256)

    def _load_model(self) -> None:
        from SegVol_segment_anything import sam_model_registry
        from SegVol_segment_anything.network.model import SegVol

        script_dir = os.path.dirname(os.path.abspath(__file__))
        if script_dir not in sys.path:
            sys.path.append(script_dir)

        args = Namespace(
            test_mode=True,
            resume=str(self.checkpoint_path),
            infer_overlap=0.5,
            spatial_size=self._spatial_size,
            patch_size=(4, 16, 16),
            clip_ckpt=str(self.checkpoint_path),
        )
        sam = sam_model_registry["vit"](args=args)
        model = SegVol(
            image_encoder=sam.image_encoder,
            mask_decoder=sam.mask_decoder,
            prompt_encoder=sam.prompt_encoder,
            clip_ckpt=args.clip_ckpt,
            roi_size=args.spatial_size,
            patch_size=args.patch_size,
            test_mode=args.test_mode,
        ).cuda()
        model = torch.nn.DataParallel(model, device_ids=[0])

        if os.path.isfile(args.resume):
            ckpt = torch.load(args.resume, map_location="cuda:0")
            model.load_state_dict(ckpt["model"], strict=False)
        self.model = model.eval()

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._orig_shape = image.shape
        # SegVol pipeline: DimTranspose → ForegroundNorm → MinMax → SpatialPad → CropForeground
        img = np.swapaxes(image, -1, -3)  # DimTranspose: swap first and last spatial axes
        self._shape_after_dimtranspose = img.shape
        img = _foreground_normalize(img)
        img = _minmax_normalize(img)

        # Add channel dim for MONAI-like ops
        img_c = img[np.newaxis]  # (1, D, H, W) after dimtranspose

        # SpatialPad
        pad_amounts = np.maximum(np.array(self._spatial_size) - np.array(img.shape), 0)
        pad_before = pad_amounts // 2
        pad_after = pad_amounts - pad_before
        if np.any(pad_amounts > 0):
            img_c = np.pad(
                img_c,
                [(0, 0)] + [(pb, pa) for pb, pa in zip(pad_before, pad_after)],
                mode="constant",
            )
        self._pad_before = pad_before

        # CropForeground
        fg_mask = img_c[0] > 0
        nz = np.argwhere(fg_mask)
        if len(nz) > 0:
            start = nz.min(axis=0)
            end = nz.max(axis=0) + 1
        else:
            start = np.zeros(3, dtype=int)
            end = np.array(img_c.shape[1:])
        self._fg_start = start
        self._fg_end = end
        img_cropped = img_c[:, start[0]:end[0], start[1]:end[1], start[2]:end[2]]
        self._cropped_shape = img_cropped.shape[1:]

        # Zoom-out (resize to spatial_size)
        img_t = torch.from_numpy(img_cropped).float().unsqueeze(0)  # (1, 1, D, H, W)
        img_zo = F.interpolate(img_t, size=self._spatial_size, mode="nearest-exact")

        self._img_cropped = img_t  # (1, 1, D_c, H_c, W_c)
        self._img_zoom_out = img_zo  # (1, 1, 32, 256, 256)

    def _transform_coords_to_model(self, coords: np.ndarray) -> np.ndarray:
        """Transform canonical-space coords through SegVol's pipeline."""
        # DimTranspose
        c = coords.copy()
        c = c[:, [2, 1, 0]]  # swap first and last

        # SpatialPad offset
        c = c + self._pad_before

        # CropForeground offset
        c = c - self._fg_start
        c = np.clip(c, 0, np.array(self._cropped_shape) - 1)

        return c

    def _transform_coords_to_zoomed(self, coords: np.ndarray) -> np.ndarray:
        """Further scale to zoom-out spatial_size."""
        c = self._transform_coords_to_model(coords)
        scale = np.array(self._spatial_size) / np.array(self._cropped_shape)
        return np.round(c * scale).astype(int)

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        from SegVol_segment_anything.monai_inferers_utils import (
            sliding_window_inference,
        )

        spatial = self._spatial_size
        cropped = self._cropped_shape

        # Determine prompt type
        use_point = prompt.has_points
        use_box = prompt.has_boxes_3d

        # Build prompt arguments
        point_arg = None
        box_arg = None
        binary_prompt_full = None

        if use_point:
            coords_zo = self._transform_coords_to_zoomed(prompt.points)
            labels = prompt.point_labels
            coords_t = torch.from_numpy(coords_zo).float()
            labels_t = torch.from_numpy(labels).float()
            point_arg = (coords_t.unsqueeze(0).cuda(), labels_t.unsqueeze(0).cuda())
            bp_resize = _build_binary_points(coords_t, labels_t, spatial)
            binary_prompt_full = F.interpolate(
                bp_resize[None, None].float(), size=cropped, mode="nearest"
            )[0, 0]

        if use_box:
            bb_min, bb_max = prompt.boxes_3d
            zo_coords = self._transform_coords_to_zoomed(np.array([bb_min, bb_max]))
            box_flat = np.concatenate([zo_coords[0], zo_coords[1]])
            box_arg = torch.from_numpy(box_flat).float().unsqueeze(0).cuda()
            bc_resize = _build_binary_cube(box_arg, spatial)
            binary_prompt_full = F.interpolate(
                bc_resize[None, None].float(), size=cropped, mode="nearest"
            )[0, 0]

        # ---- Zoom-out inference ----
        logits_zo = self.model(self._img_zoom_out.cuda(), text=None, boxes=box_arg, points=point_arg)
        logits_full = F.interpolate(logits_zo.cpu(), size=cropped, mode="nearest")[0, 0]

        # ---- Zoom-in ROI ----
        roi = _logits2roi(spatial, logits_full)
        if roi is None:
            # No foreground detected — return zeros
            return np.zeros(self._orig_shape, dtype=np.uint8), None

        d1, h1, w1, d2, h2, w2 = roi
        img_crop_roi = self._img_cropped[:, :, d1:d2 + 1, h1:h2 + 1, w1:w2 + 1]
        global_pred = (torch.sigmoid(logits_full[d1:d2 + 1, h1:h2 + 1, w1:w2 + 1]) > 0.5).long()

        prompt_ref = None
        if binary_prompt_full is not None:
            bp_crop = binary_prompt_full[d1:d2 + 1, h1:h2 + 1, w1:w2 + 1]
            prompt_ref = (bp_crop[None, None], global_pred[None, None])

        # Zoom-in with sliding window inference and prompt reflection
        logits_roi = sliding_window_inference(
            img_crop_roi.cuda(),
            prompt_ref,
            spatial,
            1,
            self.model,
            0.5,
            text=None,
            use_box=use_box,
            use_point=use_point,
        )

        seg_roi = (torch.sigmoid(logits_roi.cpu().squeeze()) > 0.5).numpy().astype(np.uint8)

        # ---- Inverse transforms → original shape ----
        seg_cropped = np.zeros(cropped, dtype=np.uint8)
        seg_cropped[d1:d2 + 1, h1:h2 + 1, w1:w2 + 1] = seg_roi

        # Un-CropForeground
        shape_after_dimtranspose = self._shape_after_dimtranspose
        pad_total = self._pad_before * 2  # approximate
        padded_shape = np.array(shape_after_dimtranspose) + np.maximum(
            np.array(self._spatial_size) - np.array(shape_after_dimtranspose), 0
        )
        seg_padded = np.zeros(tuple(padded_shape.astype(int)), dtype=np.uint8)
        s, e = self._fg_start, self._fg_start + np.array(cropped)
        seg_padded[s[0]:e[0], s[1]:e[1], s[2]:e[2]] = seg_cropped

        # Un-SpatialPad
        pb = self._pad_before
        seg_unpadded = seg_padded[
            pb[0]:pb[0] + shape_after_dimtranspose[0],
            pb[1]:pb[1] + shape_after_dimtranspose[1],
            pb[2]:pb[2] + shape_after_dimtranspose[2],
        ]

        # Un-DimTranspose
        seg_orig = np.swapaxes(seg_unpadded, -1, -3)

        # Ensure shape matches
        if seg_orig.shape != self._orig_shape:
            seg_orig = _resize_seg(seg_orig, self._orig_shape)

        return seg_orig.astype(np.uint8), None


def _resize_seg(seg: np.ndarray, target_shape: tuple) -> np.ndarray:
    t = torch.from_numpy(seg.astype(np.float32))[None, None]
    r = F.interpolate(t, size=tuple(target_shape), mode="nearest")
    return r[0, 0].numpy()
