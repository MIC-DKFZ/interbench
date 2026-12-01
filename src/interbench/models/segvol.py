"""SegVol wrapper — 3D volumetric inference with zoom-out / zoom-in strategy.

Upstream: BAAI-DCAI SegVol ``inference_demo.py``, https://github.com/BAAI-DCAI/SegVol.

The checkpoint (``SegVol_v1.pth``) is loaded with ``strict=True`` as upstream
(``inference_demo.py`` ``main``, L196:
``segvol_model.load_state_dict(checkpoint['model'], strict=True)``), so no weight can
silently fail to load.  With the installed library versions the raw checkpoint does not
load strictly, for two reasons that are library-version artefacts only, so they are
reconciled before the strict load:

a. ``transformers`` >= 5 ``CLIPTextModel`` no longer has the ``text_model.`` level, so
   the 196 text-encoder weights are stored as
   ``module.text_encoder.clip_text_model.text_model.*`` but expected as
   ``module.text_encoder.clip_text_model.*``: the prefix is stripped.  The checkpoint's
   ``...embeddings.position_ids`` is a non-persistent buffer in the new
   ``CLIPTextModel`` (``arange(77)``, not a weight) and is dropped.
b. MONAI >= 1.4 ``TransformerBlock`` always builds ``cross_attn`` and
   ``norm_cross_attn`` (84 tensors for the 12 ViT blocks) but only calls them when
   ``with_cross_attention=True``; SegVol's ViT uses ``with_cross_attention=False``, so
   these modules never run and are absent from the checkpoint.  They keep the model's
   own values (filled into the state dict) so that the load can be strict.

Any other missing / unexpected key is not reconciled: the load then falls back to
``strict=False`` and logs a warning listing those keys.
"""

from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt


def _load_segvol():
    """The upstream modules (SegVol @ 733f71f, see interbench.models.upstream), with two adaptations applied once:
    - MONAI >= 1.4 renamed ViT's ``pos_embed`` argument to ``proj_type``; the encoder is built with the new name.
    - Clicks are clamped into the volume before they become the binary point map of a zoom-in window (a click at the
      border of a window can otherwise round to one voxel outside it).
    """
    from interbench.models.upstream import load

    sav, build_sam, network_model, inferers = load(
        "segvol", "segment_anything_volumetric", "segment_anything_volumetric.build_sam", "network.model",
        "utils.monai_inferers_utils",
    )
    if not getattr(inferers, "_interbench_adapted", False):
        vit = build_sam.ViT

        def ViT(*args, pos_embed=None, **kwargs):  # noqa: N802 - replaces the class name
            return vit(*args, proj_type=pos_embed, **kwargs)

        build_points = inferers.build_binary_points

        def build_binary_points(points, labels, shape):
            points = torch.clamp(points, min=torch.tensor([0, 0, 0]), max=torch.tensor(shape) - 1)
            return build_points(points, labels, shape)

        build_sam.ViT = ViT
        inferers.build_binary_points = build_binary_points
        inferers._interbench_adapted = True
    return sav.sam_model_registry, network_model.SegVol, inferers.sliding_window_inference


def _tokenizer_dir() -> str:
    """The CLIP tokenizer files of the released model (Hugging Face BAAI/SegVol), in a folder of their own, so the
    tokenizer loads without the repository's custom model code."""
    from huggingface_hub import snapshot_download

    from interbench.models.upstream import upstream_root

    return snapshot_download(
        "BAAI/SegVol", local_dir=upstream_root() / "segvol-tokenizer",
        allow_patterns=["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"],
    )

_TEXT_MODEL_PREFIX = "text_encoder.clip_text_model.text_model."
_UNUSED_CROSS_ATTN = (".cross_attn.", ".norm_cross_attn.")


def _reconcile_state_dict(
    state: dict[str, torch.Tensor], model: torch.nn.Module
) -> tuple[dict[str, torch.Tensor], list[str], list[str]]:
    """Map *state* onto *model*'s keys (see module docstring, a/b).

    Returns the new state dict and the keys that are still missing / unexpected.
    """
    model_state = model.state_dict()
    out: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k in model_state:
            out[k] = v
            continue
        if _TEXT_MODEL_PREFIX in k:
            k_new = k.replace(_TEXT_MODEL_PREFIX, "text_encoder.clip_text_model.", 1)
            if k_new in model_state:
                out[k_new] = v
                continue
            if k_new.endswith("embeddings.position_ids"):
                continue  # non-persistent buffer in transformers >= 5
        out[k] = v  # unexpected; reported below
    # Unused cross-attention modules of MONAI's TransformerBlock (with_cross_attention=False)
    for k, v in model_state.items():
        if k not in out and k.startswith("module.image_encoder.blocks.") and any(
            s in k for s in _UNUSED_CROSS_ATTN
        ):
            out[k] = v
    missing = sorted(set(model_state) - set(out))
    unexpected = sorted(set(out) - set(model_state))
    return out, missing, unexpected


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
    """Build a binary volume from point prompts (matches reference build_binary_points)."""
    coords, labels = coords.cpu(), labels.cpu()
    vol = torch.zeros(shape)
    pos = labels == 1
    if pos.any():
        pts = coords[pos].round().long()
        pts[:, 0] = pts[:, 0].clamp(0, shape[0] - 1)
        pts[:, 1] = pts[:, 1].clamp(0, shape[1] - 1)
        pts[:, 2] = pts[:, 2].clamp(0, shape[2] - 1)
        vol[pts[:, 0], pts[:, 1], pts[:, 2]] = 1
    return vol


def _build_binary_cube(box: torch.Tensor, shape: tuple) -> torch.Tensor:
    """Build a binary volume from a box prompt (matches reference build_binary_cube)."""
    mn = box[0, :3].cpu().int().tolist()
    mx = box[0, 3:].cpu().int().tolist()
    vol = torch.zeros(shape)
    vol[mn[0] : mx[0] + 1, mn[1] : mx[1] + 1, mn[2] : mx[2] + 1] = 1
    return vol


def _logits2roi(spatial_size: tuple, logits: torch.Tensor):
    """Get ROI coordinates from zoom-out logits (matches reference logits2roi_coor).

    Pads the detected foreground bounding-box so the ROI is at least
    as large as *spatial_size* in every dimension.
    """
    pred = torch.sigmoid(logits) > 0.5
    nz = torch.nonzero(pred)
    if nz.shape[0] == 0:
        return None
    mins = nz.min(dim=0).values
    maxs = nz.max(dim=0).values
    crop = maxs - mins + 1
    pad = [max(0, s - c.item()) for s, c in zip(spatial_size, crop)]
    shape = logits.shape
    d1 = max(0, mins[0].item() - pad[0] // 2)
    h1 = max(0, mins[1].item() - pad[1] // 2)
    w1 = max(0, mins[2].item() - pad[2] // 2)
    d2 = min(shape[0], maxs[0].item() + pad[0] // 2)
    h2 = min(shape[1], maxs[1].item() + pad[1] // 2)
    w2 = min(shape[2], maxs[2].item() + pad[2] // 2)
    return d1, h1, w1, d2, h2, w2


@register_model
class SegVolModel(InteractiveModel):
    name = "segvol"
    dim = 3
    supported_prompt_types = {"points", "boxes"}
    _spatial_size = (32, 256, 256)

    def _load_model(self) -> None:
        sam_model_registry, SegVol, self._sliding_window_inference = _load_segvol()  # noqa: N806
        args = Namespace(
            test_mode=True,
            resume=str(self.checkpoint_path),
            infer_overlap=0.5,
            spatial_size=self._spatial_size,
            patch_size=(4, 16, 16),
            clip_ckpt=_tokenizer_dir(),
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
            # No block of SegVol's ViT may use cross attention, else (b) would hide real weights
            assert not any(
                getattr(b, "with_cross_attention", False)
                for b in model.module.image_encoder.blocks
            )
            state, missing, unexpected = _reconcile_state_dict(ckpt["model"], model)
            if missing or unexpected:
                logger.warning(
                    "segvol: checkpoint does not load strictly, falling back to "
                    f"strict=False. Missing keys: {missing}. Unexpected keys: {unexpected}."
                )
                model.load_state_dict(state, strict=False)
            else:
                model.load_state_dict(state, strict=True)
        self.model = model.eval()

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image
        self._orig_shape = image.shape
        # SegVol test pipeline: ForegroundNorm → MinMax → CropForeground
        # DimTranspose is NOT needed: load_nifti_canonical already returns
        # (Z, Y, X), matching the order SegVol expects after its DimTranspose
        # of MONAI's (X, Y, Z) LoadImage output.
        img = _foreground_normalize(image)
        img = _minmax_normalize(img)

        img_c = img[np.newaxis]  # (1, D, H, W) after dimtranspose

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
        img_cropped = img_c[:, start[0] : end[0], start[1] : end[1], start[2] : end[2]]
        self._cropped_shape = img_cropped.shape[1:]

        # Zoom-out (resize to spatial_size)
        img_t = torch.from_numpy(img_cropped).float().unsqueeze(0)  # (1, 1, D, H, W)
        img_zo = F.interpolate(img_t, size=self._spatial_size, mode="nearest-exact")

        self._img_cropped = img_t  # (1, 1, D_c, H_c, W_c)
        self._img_zoom_out = img_zo  # (1, 1, 32, 256, 256)

    def _transform_coords_to_model(self, coords: np.ndarray) -> np.ndarray:
        """Transform canonical-space coords through SegVol's pipeline."""
        c = coords.copy()
        c = c - self._fg_start  # CropForeground offset
        c = np.clip(c, 0, np.array(self._cropped_shape) - 1)
        return c

    def _transform_coords_to_zoomed(self, coords: np.ndarray) -> np.ndarray:
        """Further scale to zoom-out spatial_size."""
        c = self._transform_coords_to_model(coords)
        scale = np.array(self._spatial_size) / np.array(self._cropped_shape)
        return np.round(c * scale).astype(int)

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        """
        SegVol has an inherent limitation in interactive mode. If performance
        is poor, we might consider not using zoom-out for refinements
        """

        # Seed torch RNG so that select_points inside the zoom-in sliding
        # window is deterministic for a given prompt configuration.
        torch.manual_seed(42)

        spatial = self._spatial_size
        cropped = self._cropped_shape

        # Determine prompt type
        use_point = prompt.has_points
        use_box = prompt.has_boxes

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
            box = np.asarray(prompt.boxes[-1], dtype=float)
            box_min = np.array([box[0, 0], box[1, 0], box[2, 0]], dtype=float)
            box_max = np.array([box[0, 1], box[1, 1], box[2, 1]], dtype=float)
            box_min, box_max = np.minimum(box_min, box_max), np.maximum(box_min, box_max)
            zo_coords = self._transform_coords_to_zoomed(np.array([box_min, box_max]))
            box_flat = np.concatenate([zo_coords[0], zo_coords[1]])
            box_arg = torch.from_numpy(box_flat).float().unsqueeze(0).cuda()
            bc_resize = _build_binary_cube(box_arg, spatial)
            binary_prompt_full = F.interpolate(
                bc_resize[None, None].float(), size=cropped, mode="nearest"
            )[0, 0]

        # ---- Zoom-out inference ----
        logits_zo = self.model(
            self._img_zoom_out.cuda(), text=None, boxes=box_arg, points=point_arg
        )
        logits_full = F.interpolate(logits_zo.cpu(), size=cropped, mode="nearest")[0, 0]

        # ---- Zoom-in ROI ----
        roi = _logits2roi(spatial, logits_full)
        if roi is None:
            # No foreground detected — return zeros
            return np.zeros(self._orig_shape, dtype=np.uint8), None

        d1, h1, w1, d2, h2, w2 = roi
        img_crop_roi = self._img_cropped[:, :, d1 : d2 + 1, h1 : h2 + 1, w1 : w2 + 1]
        global_pred = (
            torch.sigmoid(logits_full[d1 : d2 + 1, h1 : h2 + 1, w1 : w2 + 1]) > 0.5
        ).long()

        prompt_ref = None
        if binary_prompt_full is not None:
            bp_crop = binary_prompt_full[d1 : d2 + 1, h1 : h2 + 1, w1 : w2 + 1]
            prompt_ref = (bp_crop[None, None], global_pred[None, None])

        # Zoom-in with sliding window inference and prompt reflection
        logits_roi = self._sliding_window_inference(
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

        # Merge zoom-in logits into zoom-out logits, matching the reference:
        # zoom-out predictions are kept outside the ROI, zoom-in replaces inside.
        logits_full[d1 : d2 + 1, h1 : h2 + 1, w1 : w2 + 1] = logits_roi.cpu().squeeze()
        seg_cropped = (torch.sigmoid(logits_full) > 0.5).numpy().astype(np.uint8)

        # Un-CropForeground
        seg_full = np.zeros(self._orig_shape, dtype=np.uint8)
        s, e = self._fg_start, self._fg_start + np.array(cropped)
        seg_full[s[0] : e[0], s[1] : e[1], s[2] : e[2]] = seg_cropped

        seg_orig = seg_full

        # Ensure shape matches
        if seg_orig.shape != self._orig_shape:
            seg_orig = _resize_seg(seg_orig, self._orig_shape)

        # Quick local debug viewer: uncomment when needed.
        # self._debug_napari(prompt=prompt, seg=seg_orig)
        return seg_orig.astype(np.uint8), None

    def _debug_napari(self, prompt: Prompt, seg: np.ndarray) -> None:
        """Open a quick napari viewer with image, prompts, and prediction."""
        try:
            import napari  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "napari is required for debug visualization. Install with `pip install napari pyqt5`."
            ) from exc

        viewer = napari.Viewer(title="interbench.segvol debug")
        viewer.add_image(self._img.astype(np.float32), name="image", colormap="gray")
        viewer.add_labels(seg.astype(np.uint8), name="seg")

        box_center_slice = None
        if prompt.has_points and prompt.point_labels is not None:
            pts = prompt.points.astype(float)
            lbs = prompt.point_labels.astype(int)
            fg = pts[lbs == 1]
            bg = pts[lbs == 0]
            if len(fg) > 0:
                viewer.add_points(fg, name="points_fg", ndim=3, size=8, face_color="lime")
            if len(bg) > 0:
                viewer.add_points(bg, name="points_bg", ndim=3, size=8, face_color="red")

        if prompt.has_boxes:
            box_mask = np.zeros(self._orig_shape, dtype=np.uint8)
            centers = []
            for box in np.asarray(prompt.boxes):
                box = np.asarray(box, dtype=float)
                lo = np.array([box[0, 0], box[1, 0], box[2, 0]], dtype=int)
                hi = np.array([box[0, 1], box[1, 1], box[2, 1]], dtype=int)
                lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
                lo = np.clip(lo, 0, np.array(self._orig_shape) - 1)
                hi = np.clip(hi, 0, np.array(self._orig_shape) - 1)
                box_mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = 1
                centers.append(int((lo[0] + hi[0]) // 2))
            viewer.add_labels(box_mask, name="box_3d")
            if centers:
                box_center_slice = centers[0]

        slices = prompt.slices_with_prompts()
        if len(slices) > 0:
            viewer.dims.set_point(0, int(slices[0]))
        elif box_center_slice is not None:
            viewer.dims.set_point(0, box_center_slice)
        napari.run()


def _resize_seg(seg: np.ndarray, target_shape: tuple) -> np.ndarray:
    t = torch.from_numpy(seg.astype(np.float32))[None, None]
    r = F.interpolate(t, size=tuple(target_shape), mode="nearest")
    return r[0, 0].numpy()
