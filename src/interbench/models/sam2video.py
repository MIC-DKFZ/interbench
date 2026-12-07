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
from interbench.models.prompt_checks import check_prompt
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
    ImageNet normalise, as SAM2's ``load_video_frames``, except that the resize is bilinear here (upstream:
    Pillow's default filter, bicubic).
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
    if D < 600:  # normalised on the GPU, in place, so that it holds one copy of the frames
        tensor = torch.from_numpy(out).to(device)
        return tensor.sub_(_IMG_MEAN.to(device)).div_(_IMG_STD.to(device))
    else:  # large volumes are normalised on the CPU and then moved to the GPU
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
                "++model._target_=interbench.models.sam2_npz_predictor.SAM2VideoPredictorNPZ",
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
    supported_prompt_types = {"points", "boxes"}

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
        self._frames = None  # free the previous target's frames first
        self._frames = _preprocess_volume(image, lo, hi, self.device)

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
        check_prompt(self, prompt)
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

        return seg, None
