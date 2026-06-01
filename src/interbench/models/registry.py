"""Model and checkpoint registries."""

from __future__ import annotations

from pathlib import Path
from typing import Type

from interbench.config import get_models_root
from interbench.models.base import InteractiveModel


def _mp() -> Path:
    return get_models_root()


# Maps model name → class.  Populated lazily so that heavy imports
# (torch, monai, …) only happen when a model is actually requested.
MODEL_REGISTRY: dict[str, Type[InteractiveModel]] = {}

# Maps model name → default checkpoint path (relative to INTERBENCH_MODELS).
CHECKPOINT_REGISTRY: dict[str, str] = {
    "sam": "sam_vit_h_4b8939.pth",
    "sam2": "",  # downloaded from HuggingFace at runtime
    "medsam": "medsam_vit_b.pth",
    "sammed2d": "sam-med2d_b.pth",
    "sammed3d": "sam_med3d.pth",
    "sammed3d_turbo": "sam_med3d_turbo.pth",
    "segvol": "SegVol_v1.pth",
    "scribbleprompt": "ScribblePrompt_unet_v1_nf192_res128.pt",  # is overwritten internally though, see model code for details
    "vista3d": "model.pt",
    "nninteractive": "nnInteractive_v1.0",
    "nninteractive_dev": "nnInteractive_dev",
    "nninteractivev2": "nnInteractive_v2.0",
    "medsam2": "MedSAM2_latest.pt",
    "sam2video": "",  # downloaded from HuggingFace at runtime
}


def _register_all() -> None:
    """Import model modules to populate the registry.  Called once."""
    if MODEL_REGISTRY:
        return
    # Each module registers itself on import via ``register_model``.
    from interbench.models import (  # noqa: F401
        sam,
        sam2,
        sam2video,
        medsam,
        medsam2,
        sammed2d,
        sammed3d,
        segvol,
        scribbleprompt,
        vista3d,
        nninteractive,
        nninteractive_dev,
        nninteractivev2,
    )


def register_model(cls: Type[InteractiveModel]) -> Type[InteractiveModel]:
    """Decorator that adds a model class to the registry."""
    MODEL_REGISTRY[cls.name] = cls
    return cls


def get_model(
    name: str, device: str = "cuda", checkpoint: str | Path | None = None
) -> InteractiveModel:
    """Instantiate a model by name.

    Parameters
    ----------
    name : str
        Key in the model registry (e.g. ``"sam"``).
    device : str
        Torch device string.
    checkpoint : str or Path, optional
        Override the default checkpoint path.
    """
    _register_all()
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'.  Available: {sorted(MODEL_REGISTRY)}")

    if checkpoint is None:
        rel = CHECKPOINT_REGISTRY.get(name, "")
        checkpoint = _mp() / rel if rel else None

    return MODEL_REGISTRY[name](checkpoint_path=checkpoint, device=device)
