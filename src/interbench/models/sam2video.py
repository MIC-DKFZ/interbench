"""SAM2 Video wrapper — 3D segmentation via SAM2's video predictor.

Treats slices of a 3D medical volume as video frames and leverages SAM2's
temporal propagation to produce volumetric segmentations from sparse prompts.
Unlike MedSAM2, this uses the *original* SAM2.1 weights (not medical fine-tune).

Reference:  https://github.com/facebookresearch/sam2
Checkpoint: downloaded from HuggingFace ``facebook/sam2.1-hiera-large`` at runtime
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

# SAM2.1 hiera-large uses 1024×1024 input resolution (MedSAM2 tiny uses 512)
_MODEL_SIZE = 1024

# ImageNet statistics used for normalisation (same as SAM2's load_video_frames)
_IMG_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
_IMG_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]


def _preprocess_volume(
    image: np.ndarray,
    lo: float,
    hi: float,
    device: torch.device,
) -> torch.Tensor:
    """Convert a (D, H, W) float volume to (D, 3, 1024, 1024) normalised tensor.

    Percentile-clip → [0, 255] uint8 → PIL resize to 1024×1024 RGB → /255 →
    ImageNet normalise.  Matches SAM2's ``load_video_frames`` pipeline.
    """
    img = np.clip(image, lo, hi)
    img = ((img - lo) / (hi - lo + 1e-10) * 255.0).astype(np.uint8)

    D = img.shape[0]
    out = np.empty((D, 3, _MODEL_SIZE, _MODEL_SIZE), dtype=np.float32)
    for i in range(D):
        pil = (
            Image.fromarray(img[i])
            .convert("RGB")
            .resize(
                (_MODEL_SIZE, _MODEL_SIZE),
                Image.BILINEAR,
            )
        )
        out[i] = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
    if D < 600:  # to not hit the VRAM limit
        tensor = torch.from_numpy(out).to(device)
        mean = _IMG_MEAN.to(device)
        std = _IMG_STD.to(device)
        tensor = (tensor - mean) / std
        return tensor
    else:
        tensor = torch.from_numpy(out)
        mean = _IMG_MEAN
        std = _IMG_STD
        tensor = (tensor - mean) / std
        return tensor.to(device)


def _build_sam2_video(models_root, device: str):
    """Build SAM2.1 hiera-large video predictor (NPZ variant for tensor input).

    Uses ``SAM2VideoPredictorNPZ`` (overrides ``init_state`` to accept
    pre-processed tensors instead of a video file path) so we can feed
    medical-volume slices directly as frames.
    """
    from sam2.build_sam import build_sam2_video_predictor
    from huggingface_hub import hf_hub_download
    from hydra import initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    import sam2

    ckpt_path = hf_hub_download(
        repo_id="facebook/sam2.1-hiera-large",
        filename="sam2.1_hiera_large.pt",
        cache_dir=str(models_root) if models_root else None,
    )

    def _build_predictor():
        return build_sam2_video_predictor(
            config_file="configs/sam2.1/sam2.1_hiera_l.yaml",
            ckpt_path=ckpt_path,
            device=device,
            mode="eval",
            hydra_overrides_extra=[
                "++model._target_=interbench.models.utils.MedSAM2.predictor_npz.SAM2VideoPredictorNPZ",
            ],
        )

    if GlobalHydra.instance().is_initialized():
        return _build_predictor()

    sam2_root = Path(sam2.__file__).resolve().parent
    with initialize_config_dir(config_dir=str(sam2_root), version_base=None):
        return _build_predictor()


@register_model
class SAM2VideoModel(InteractiveModel):
    """SAM2 Video — original SAM2.1 with video-propagation inference."""

    name = "sam2video"
    dim = 3
    supported_prompt_types = {"points", "boxes_3d", "boxes_2d"}

    # ------------------------------------------------------------------ #
    # Life-cycle
    # ------------------------------------------------------------------ #

    def _load_model(self) -> None:
        cache = self.checkpoint_path.parent if self.checkpoint_path else None
        self.predictor = _build_sam2_video(cache, self.device)

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image  # (D, H, W) canonical float
        self._shape = image.shape
        lo, hi = np.percentile(image, 0.5), np.percentile(image, 99.5)
        self._lo, self._hi = float(lo), float(hi)
        self._frames = _preprocess_volume(image, lo, hi, self.device)

    # ------------------------------------------------------------------ #
    # Prompt injection
    # ------------------------------------------------------------------ #

    def _add_prompts(self, inference_state: dict, prompt: Prompt) -> None:
        """Inject all per-slice prompts into *inference_state*."""
        boxes_2d: dict[int, np.ndarray] = {}
        if prompt.has_boxes_3d:
            bb_min, bb_max = prompt.boxes_3d
            for s in range(int(bb_min[0]), int(bb_max[0]) + 1):
                boxes_2d[s] = np.array([bb_min[1], bb_min[2], bb_max[1], bb_max[2]], dtype=float)
        if prompt.has_boxes_2d:
            for s, b in prompt.boxes_2d.items():
                boxes_2d[s] = np.asarray(b, dtype=float)

        slices: set[int] = set()
        if prompt.has_points:
            slices.update(prompt.points[:, 0].astype(int).tolist())
        slices.update(boxes_2d.keys())

        for s in sorted(slices):
            points_xy = None
            labels = None
            box = None

            if prompt.has_points:
                mask = prompt.points[:, 0].astype(int) == s
                if mask.any():
                    jk = prompt.points[mask][:, 1:3].astype(float)
                    points_xy = jk[:, ::-1].copy()
                    labels = prompt.point_labels[mask].astype(int)

            if s in boxes_2d:
                b = boxes_2d[s]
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

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        D, H, W = self._shape
        seg = np.zeros((D, H, W), dtype=np.uint8)

        # --- forward pass ---
        inference_state = self.predictor.init_state(
            self._frames,
            video_height=H,
            video_width=W,
        )
        self._add_prompts(inference_state, prompt)

        for frame_idx, _, mask_logits in self.predictor.propagate_in_video(inference_state):
            seg[frame_idx] |= (mask_logits[0] > 0.0).cpu().numpy().squeeze().astype(np.uint8)

        # --- backward pass ---
        self.predictor.reset_state(inference_state)
        inference_state = self.predictor.init_state(
            self._frames,
            video_height=H,
            video_width=W,
        )
        self._add_prompts(inference_state, prompt)

        for frame_idx, _, mask_logits in self.predictor.propagate_in_video(
            inference_state, reverse=True
        ):
            seg[frame_idx] |= (mask_logits[0] > 0.0).cpu().numpy().squeeze().astype(np.uint8)

        self.predictor.reset_state(inference_state)

        # self._debug_napari(prompt=prompt, seg=seg)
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
        viewer = napari.Viewer(title="interbench.sam2video debug")
        viewer.add_image(
            self._img.astype(np.float32),
            name="image",
            colormap="gray",
            contrast_limits=(self._lo, self._hi),
        )
        viewer.add_labels(seg.astype(np.uint8), name="seg")

        if prompt.has_points and prompt.point_labels is not None:
            pts = prompt.points.astype(float)
            lbs = prompt.point_labels.astype(int)
            fg, bg = pts[lbs == 1], pts[lbs == 0]
            if len(fg):
                viewer.add_points(fg, name="points_fg", ndim=3, size=8, face_color="lime")
            if len(bg):
                viewer.add_points(bg, name="points_bg", ndim=3, size=8, face_color="red")

        box_center_slice = None
        if prompt.has_boxes_3d:
            bb_min, bb_max = prompt.boxes_3d
            lo = np.minimum(bb_min, bb_max).astype(int)
            hi = np.maximum(bb_min, bb_max).astype(int)
            lo = np.clip(lo, 0, np.array(self._shape) - 1)
            hi = np.clip(hi, 0, np.array(self._shape) - 1)
            box_mask = np.zeros(self._shape, dtype=np.uint8)
            box_mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = 1
            viewer.add_labels(box_mask, name="box_3d")
            box_center_slice = int((lo[0] + hi[0]) // 2)

        if prompt.has_boxes_2d:
            polys = [
                np.array(
                    [[s, jmin, kmin], [s, jmin, kmax], [s, jmax, kmax], [s, jmax, kmin]],
                    dtype=float,
                )
                for s, box in sorted(prompt.boxes_2d.items())
                for jmin, kmin, jmax, kmax in [np.asarray(box, dtype=float)]
            ]
            if polys:
                viewer.add_shapes(
                    polys,
                    shape_type="polygon",
                    name="boxes_2d",
                    edge_color="yellow",
                    face_color="transparent",
                    edge_width=2,
                )

        slices = prompt.slices_with_prompts()
        if len(slices):
            viewer.dims.set_point(0, int(slices[0]))
        elif box_center_slice is not None:
            viewer.dims.set_point(0, box_center_slice)
        napari.run()
