"""Build a MedSAM2 video predictor from checkpoint + Hydra config.

Mirrors ``sam2.build_sam.build_sam2_video_predictor_npz`` from the official
MedSAM2 repository but uses our vendored :class:`SAM2VideoPredictorNPZ`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from hydra.utils import instantiate

logger = logging.getLogger(__name__)

_CONFIGS_DIR = str(Path(__file__).resolve().parent / "configs")

# Fully-qualified target for our vendored NPZ predictor
_NPZ_TARGET = (
    "interbench.models.utils.MedSAM2.predictor_npz.SAM2VideoPredictorNPZ"
)


def build_medsam2_video_predictor(
    config_file: str = "sam2.1_hiera_t512.yaml",
    ckpt_path: str | Path | None = None,
    device: str = "cuda",
):
    """Build the MedSAM2 video predictor (NPZ variant).

    Parameters
    ----------
    config_file : str
        YAML config file name inside the vendored ``configs/`` directory.
    ckpt_path : str or Path, optional
        Path to a MedSAM2 checkpoint (e.g. ``MedSAM2_latest.pt``).
    device : str
        Torch device string (default ``"cuda"``).
    """
    hydra_overrides = [
        f"++model._target_={_NPZ_TARGET}",
        # Postprocessing — matching official MedSAM2 build
        "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
        "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
        "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
        "++model.binarize_mask_from_pts_for_mem_enc=true",
        "++model.fill_hole_area=8",
    ]

    # Use our vendored configs directory
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=_CONFIGS_DIR, version_base="1.2"):
        cfg = compose(config_name=config_file, overrides=hydra_overrides)
    OmegaConf.resolve(cfg)
    model = instantiate(cfg.model, _recursive_=True)

    # Load checkpoint
    if ckpt_path is not None:
        sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        if "model" in sd:
            sd = sd["model"]
        missing, unexpected = model.load_state_dict(sd, strict=True)
        if missing:
            logger.warning("MedSAM2 missing keys: %s", missing)
        if unexpected:
            logger.warning("MedSAM2 unexpected keys: %s", unexpected)
        logger.info("Loaded MedSAM2 checkpoint from %s", ckpt_path)

    model = model.to(device)
    model.eval()
    return model
