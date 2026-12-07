"""Model and checkpoint registries."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Type

from loguru import logger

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
    "sam2": "",  # SAM 2.1 hiera-large, downloaded from HuggingFace at runtime
    "medsam": "medsam_vit_b.pth",
    "sammed2d": "sam-med2d_b.pth",
    "sammed3d": "sam_med3d_turbo.pth",
    "segvol": "SegVol_v1.pth",
    "scribbleprompt": "ScribblePrompt_unet_v1_nf192_res128.pt",  # handed to ScribblePrompt as its weights path
    "vista3d": "model.pt",
    "nninteractive": "nnInteractive_v2.0",
    "nninteractive_3dbbox": "nnInteractive_v2.0_3DBBox",
    # nnInteractive v1.0, the first public release (the pre-release model of the paper)
    "nninteractive_v1": "nnInteractive_v1.0",
    "medsam2": "MedSAM2_latest.pt",
    "sam2video": "",  # downloaded from HuggingFace at runtime
    # SAM 3 tracker: snapshot directory of facebook/sam3 if present, else the HF hub (gated)
    "sam3": "sam3",
    "sam3video": "sam3",
    # µSAM2: micro_sam's registered weights, which must be present (a missing file raises, nothing is downloaded)
    "usam2_t": "usam2/hvit_t_cells.pt",
    "usam2_l": "usam2/hvit_l_cells.pt",
    "usam2_s_em_mito": "usam2/hvit_s_em_mito.pt",
    "usam2_s_em_nuclei": "usam2/hvit_s_em_nuclei.pt",
}


# model name → checkpoint above, but registration is by module: import each one
# independently so a missing *optional* dependency (opencv, monai, …) only skips
# that model instead of aborting registration for every model.
_MODEL_MODULES = (
    "sam",
    "sam2",
    "sam2video",
    "sam3",
    "sam3video",
    "medsam",
    "medsam2",
    "sammed2d",
    "sammed3d",
    "segvol",
    "scribbleprompt",
    "vista3d",
    "nninteractive",
    "usam2",
)

# module name → import error, for models whose optional deps are not installed.
_UNAVAILABLE_MODELS: dict[str, str] = {}
_BUILTINS_IMPORTED = False


def known_model_names() -> set[str]:
    """Names of the built-in models and of every model registered so far, without importing the model modules."""
    return set(CHECKPOINT_REGISTRY) | set(MODEL_REGISTRY)


def _register_all() -> None:
    """Import model modules to populate the registry.  Called once.

    Each module self-registers on import via ``register_model``.  Modules whose
    optional dependencies are missing are skipped (not fatal) so that installing
    only the groups you run is enough.
    """
    global _BUILTINS_IMPORTED
    if _BUILTINS_IMPORTED:
        return
    _BUILTINS_IMPORTED = True
    for mod in _MODEL_MODULES:
        try:
            importlib.import_module(f"interbench.models.{mod}")
        except ImportError as exc:  # optional deps for a model we may not be running
            _UNAVAILABLE_MODELS[mod] = str(exc)
            logger.debug(
                f"Model module '{mod}' unavailable (missing optional dependency): {exc}"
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
        hint = ""
        if _UNAVAILABLE_MODELS:
            hint = (
                f"  Some model modules were skipped due to missing optional "
                f"dependencies: {sorted(_UNAVAILABLE_MODELS)}. If '{name}' is one of "
                f"them, install its extra (e.g. pip install -e '.[{name}]')."
            )
        raise KeyError(f"Unknown model '{name}'.  Available: {sorted(MODEL_REGISTRY)}.{hint}")

    if checkpoint is None:
        rel = CHECKPOINT_REGISTRY.get(name, "")
        checkpoint = _mp() / rel if rel else None

    return MODEL_REGISTRY[name](checkpoint_path=checkpoint, device=device)
