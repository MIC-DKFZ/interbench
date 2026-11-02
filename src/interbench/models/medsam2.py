"""MedSAM2 wrapper — 3D segmentation via SAM2 video predictor.

MedSAM2 treats a 3D medical volume as a "video" (axis 0 = frame index) and uses
SAM2's video-prediction architecture (SAM2.1 hiera-tiny, 512 px) fine-tuned on
medical data.  A prompt (box or point) on one or more key slices is propagated
bidirectionally through the volume.  Despite sliced processing, it is a **3D
model** — a single prompt produces a full volumetric segmentation.

Preprocessing and inference follow the bowang-lab/MedSAM2 repository (commit
``332f30d``):

* Intensity normalisation depends on the modality (``self.modality``, set by the
  runner from ``dataset.json``).

  * CT (:func:`interbench.models.base.is_ct`): clip to the soft-tissue window
    WL 40 / WW 400 = [-160, 240] HU, then min-max scale the clipped volume to
    [0, 255] and cast to uint8.  Upstream: ``medsam2_infer_3D_CT.py`` L220-224
    (clip to a CT window, ``(x - min) / (max - min) * 255``, ``np.uint8``) and
    ``examples/infer_CT_LUNA25.py`` L80-90 (``preprocess``, CT branch: window
    ``[WL - WW/2, WL + WW/2]``).  The scripts take the window from the dataset
    (DeepLesion DICOM windows, lung window for LUNA25); for general CT targets we
    use the soft-tissue window WL 40 / WW 400 (MedSAM2 paper, CT preprocessing).
  * Everything else (MRI, PET, US, microCT, unknown): ``lo, hi`` = 0.5/99.5
    percentiles of the voxels ``> 0`` of the whole volume, clip, min-max scale the
    clipped volume to [0, 255], set voxels that were ``== 0`` back to 0, uint8.
    Upstream: ``examples/infer_CT_LUNA25.py`` L91-102 (``preprocess``, non-CT
    branch).  If a volume has no voxel ``> 0`` the percentiles fall back to all
    voxels (upstream would fail on an empty selection).

* Slices are converted to RGB and resized to 512 x 512 with Pillow's default
  filter (bicubic for RGB images) as upstream ``img_rgb.resize((image_size,
  image_size))`` (``medsam2_infer_3D_CT.py`` L152, ``examples/infer_CT_LUNA25.py``
  L123, ``medsam2_infer_CT_lesion_npz_recist.py`` L274), then /255 and ImageNet
  normalised.
* ``init_state`` / ``add_new_points_or_box`` / ``propagate_in_video`` run under
  ``torch.inference_mode()`` + ``torch.autocast("cuda", dtype=torch.bfloat16)``
  (``medsam2_infer_3D_CT.py`` L256, ``examples/infer_CT_LUNA25.py`` L172,
  ``medsam2_infer_CT_lesion_npz_recist.py`` L339).
* Every ``predict`` injects all clicks / box slices of the accumulated prompt into
  a fresh state, runs a forward pass, resets, runs a reverse pass and ORs the
  masks (``medsam2_infer_3D_CT.py`` L256-283; MedSAM2 has no upstream multi-round
  click refinement).  Logits are thresholded at 0; no largest-connected-component
  filtering (upstream applies ``getLargestCC`` for single DeepLesion lesions only)
  and no orientation flip.

Reference:  https://github.com/bowang-lab/MedSAM2
Checkpoint: MedSAM2_latest.pt  (HuggingFace wanglab/MedSAM2)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from interbench.models.base import InteractiveModel, is_ct
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

# Target model resolution (must match the config's ``image_size``)
_MODEL_SIZE = 512

# ImageNet statistics used for normalisation (same as SAM2 / MedSAM2)
_IMG_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
_IMG_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]

# CT soft-tissue window (WL 40, WW 400)
_CT_WINDOW = (40.0 - 400.0 / 2, 40.0 + 400.0 / 2)


def _normalize_intensity(image: np.ndarray, ct: bool) -> tuple[np.ndarray, float, float]:
    """Official MedSAM2 intensity normalisation → (uint8 volume, lo, hi)."""
    if ct:
        lo, hi = _CT_WINDOW
    else:
        fg = image[image > 0]
        if fg.size == 0:
            fg = image
        lo, hi = float(np.percentile(fg, 0.5)), float(np.percentile(fg, 99.5))
    img = np.clip(image, lo, hi)
    img_min, img_max = float(img.min()), float(img.max())
    img = (img - img_min) / (img_max - img_min + 1e-10) * 255.0
    if not ct:
        img[image == 0] = 0
    return np.uint8(img), lo, hi


def _preprocess_volume(img: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert a (D, H, W) uint8 volume to a (D, 3, 512, 512) normalised tensor.

    Upstream ``resize_grayscale_to_rgb_and_resize``: PIL RGB → resize with Pillow's
    default filter → /255 → ImageNet normalise.
    """
    D = img.shape[0]
    out = np.empty((D, 3, _MODEL_SIZE, _MODEL_SIZE), dtype=np.float32)
    for i in range(D):
        pil = Image.fromarray(img[i]).convert("RGB").resize((_MODEL_SIZE, _MODEL_SIZE))
        out[i] = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0

    tensor = torch.from_numpy(out).to(device)
    return (tensor - _IMG_MEAN.to(device)) / _IMG_STD.to(device)


@register_model
class MedSAM2Model(InteractiveModel):
    """MedSAM2 — medical SAM2 with video-propagation inference."""

    name = "medsam2"
    dim = 3
    supported_prompt_types = {"points", "boxes"}

    # ------------------------------------------------------------------ #
    # Life-cycle
    # ------------------------------------------------------------------ #

    def _load_model(self) -> None:
        from interbench.models.utils.MedSAM2.build import (
            build_medsam2_video_predictor,
        )

        self.predictor = build_medsam2_video_predictor(
            config_file="sam2.1_hiera_t512.yaml",
            ckpt_path=self.checkpoint_path,
            device=self.device,
        )

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image  # (D, H, W) canonical float
        self._shape = image.shape
        img_u8, self._lo, self._hi = _normalize_intensity(image, is_ct(self.modality))
        self._frames = _preprocess_volume(img_u8, self.device)

    # ------------------------------------------------------------------ #
    # Prompt injection
    # ------------------------------------------------------------------ #

    def _add_prompts(self, inference_state: dict, prompt: Prompt) -> None:
        """Inject all per-slice prompts into *inference_state*."""
        boxes_2d: dict[int, np.ndarray] = {}
        if prompt.has_boxes:
            for box in np.asarray(prompt.boxes):
                box = np.asarray(box, dtype=float)
                i_min, i_max = box[0]
                j_min, j_max = box[1]
                k_min, k_max = box[2]
                for s in range(int(i_min), int(i_max) + 1):
                    boxes_2d[s] = np.array([j_min, k_min, j_max, k_max], dtype=float)

        # Collect all slices that have any prompt
        slices: set[int] = set()
        if prompt.has_points:
            slices.update(prompt.points[:, 0].astype(int).tolist())
        slices.update(boxes_2d.keys())

        for s in sorted(slices):
            points_xy = None
            labels = None
            box = None

            # --- points ---
            if prompt.has_points:
                mask = prompt.points[:, 0].astype(int) == s
                if mask.any():
                    jk = prompt.points[mask][:, 1:3].astype(float)
                    # Interbench (j, k) → SAM2 (x, y) = (k, j)
                    points_xy = jk[:, ::-1].copy()
                    labels = prompt.point_labels[mask].astype(int)

            # --- 2D box (from boxes_2d or projected boxes_3d) ---
            if s in boxes_2d:
                b = boxes_2d[s]
                # (jmin, kmin, jmax, kmax) → (x_min, y_min, x_max, y_max) = (kmin, jmin, kmax, jmax)
                box = np.array([b[1], b[0], b[3], b[2]])

            if points_xy is None and box is None:
                continue

            self.predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=int(s),
                obj_id=1,
                points=points_xy,
                labels=labels,
                box=box,
                normalize_coords=True,
            )

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    def _propagate(self, prompt: Prompt, seg: np.ndarray, reverse: bool) -> None:
        """Fresh state, inject *prompt*, propagate in one direction and OR into *seg*."""
        D, H, W = self._shape
        inference_state = self.predictor.init_state(self._frames, video_height=H, video_width=W)
        self._add_prompts(inference_state, prompt)
        for frame_idx, _, mask_logits in self.predictor.propagate_in_video(
            inference_state,
            reverse=reverse,
        ):
            seg[frame_idx] |= (mask_logits[0] > 0.0).cpu().numpy().squeeze().astype(np.uint8)
        self.predictor.reset_state(inference_state)

    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        seg = np.zeros(self._shape, dtype=np.uint8)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self._propagate(prompt, seg, reverse=False)
            self._propagate(prompt, seg, reverse=True)
        return seg, None

    # ------------------------------------------------------------------ #
    # Debug visualisation
    # ------------------------------------------------------------------ #

    def _debug_napari(self, prompt: Prompt, seg: np.ndarray) -> None:
        """Open a napari viewer with image, prompts, and prediction."""
        try:
            import napari  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "napari is required for debug visualization. "
                "Install with `pip install napari[all]`."
            ) from exc

        D, H, W = self._shape
        viewer = napari.Viewer(title="interbench.medsam2 debug")
        viewer.add_image(
            self._img.astype(np.float32),
            name="image",
            colormap="gray",
            contrast_limits=(self._lo, self._hi),
        )
        viewer.add_labels(seg.astype(np.uint8), name="seg")

        # --- points ---
        if prompt.has_points and prompt.point_labels is not None:
            pts = prompt.points.astype(float)
            lbs = prompt.point_labels.astype(int)
            fg, bg = pts[lbs == 1], pts[lbs == 0]
            if len(fg):
                viewer.add_points(fg, name="points_fg", ndim=3, size=8, face_color="lime")
            if len(bg):
                viewer.add_points(bg, name="points_bg", ndim=3, size=8, face_color="red")

        box_center_slice = None
        if prompt.has_boxes:
            box_mask = np.zeros(self._shape, dtype=np.uint8)
            centers = []
            for box in np.asarray(prompt.boxes):
                box = np.asarray(box, dtype=float)
                lo = np.array([box[0, 0], box[1, 0], box[2, 0]], dtype=int)
                hi = np.array([box[0, 1], box[1, 1], box[2, 1]], dtype=int)
                lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
                lo = np.clip(lo, 0, np.array(self._shape) - 1)
                hi = np.clip(hi, 0, np.array(self._shape) - 1)
                box_mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = 1
                centers.append(int((lo[0] + hi[0]) // 2))
            viewer.add_labels(box_mask, name="box_3d")
            if centers:
                box_center_slice = centers[0]

        slices = prompt.slices_with_prompts()
        if len(slices):
            viewer.dims.set_point(0, int(slices[0]))
        elif box_center_slice is not None:
            viewer.dims.set_point(0, box_center_slice)
        napari.run()
