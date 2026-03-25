"""Decoupled metric computation — runs after inference via multiprocessing."""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from interbench.config import BenchmarkConfig

from interbench.evaluation.metrics import dice_score, normalized_surface_distance
from interbench.io.datasets import binarize_gt
from interbench.io.loading import load_nifti, load_nifti_canonical
from interbench.io.saving import load_json


# ---------------------------------------------------------------------- #
# Single setting
# ---------------------------------------------------------------------- #

def evaluate_setting(setting_dir: Path) -> Path | None:
    """Compute metrics for every prediction in *setting_dir*.

    Handles both static results (``*_pred.nii.gz`` directly in the dir)
    and interactive results (``iter_N/*_pred.nii.gz`` subdirectories).

    Writes ``results.json`` into *setting_dir* (or ``iter_N/results.json``
    for interactive runs).

    Returns the path of the written JSON, or ``None`` if nothing was found.
    """
    # Detect interactive iterations
    iter_dirs = sorted(setting_dir.glob("iter_*"))
    if iter_dirs:
        paths = []
        for d in iter_dirs:
            p = _evaluate_dir(d)
            if p:
                paths.append(p)
        return paths[-1] if paths else None

    return _evaluate_dir(setting_dir)


def _evaluate_dir(directory: Path) -> Path | None:
    """Evaluate all ``*_pred.nii.gz`` in a single directory."""
    pred_files = sorted(directory.glob("*_pred.nii.gz"))
    if not pred_files:
        return None

    results_path = directory / "results.json"
    if results_path.exists():
        logger.debug(f"  Skip eval {directory} (results.json exists)")
        return results_path

    results: list[dict] = []

    # Cache loaded GTs: gt_path -> (gt_data, spacing)
    gt_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for pred_path in pred_files:
        stem = pred_path.name.replace("_pred.nii.gz", "")
        meta_path = directory / f"{stem}_meta.json"
        if not meta_path.exists():
            logger.warning(f"  Missing meta for {pred_path.name}, skipping")
            continue

        meta = load_json(meta_path)
        gt_path_str = meta["gt_path"]
        raw_id = meta["label_id"]
        label_id = [int(v) for v in raw_id] if isinstance(raw_id, list) else int(raw_id)

        # Load GT (cached)
        if gt_path_str not in gt_cache:
            gt_data, spacing, _, _ = load_nifti_canonical(gt_path_str)
            gt_cache[gt_path_str] = (gt_data, spacing)
        gt_data, spacing = gt_cache[gt_path_str]
        gt_binary = binarize_gt(gt_data, label_id)

        # Load prediction (already saved in canonical orientation)
        pred_data, _, _ = load_nifti(pred_path)
        pred_binary = pred_data.astype(np.uint8)

        # Metrics
        dsc = dice_score(pred_binary, gt_binary)
        nsd = normalized_surface_distance(pred_binary, gt_binary, spacing, tolerance_mm=2.0)

        entry = {
            "case": meta.get("case", stem),
            "label_id": label_id,
            "label_name": meta.get("label_name", ""),
            "dice": dsc,
            "nsd": nsd,
        }
        # Pass through timing fields if present in meta
        for tkey in ("set_image_time_s", "predict_time_s"):
            if tkey in meta:
                entry[tkey] = meta[tkey]

        results.append(entry)

    if not results:
        return None

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    mean_dice = np.nanmean([r["dice"] for r in results])
    logger.info(f"  Evaluated {directory.name}: {len(results)} cases, mean dice={mean_dice:.4f}")
    return results_path


# ---------------------------------------------------------------------- #
# Worker wrapper (picklable)
# ---------------------------------------------------------------------- #

def _eval_worker(setting_dir_str: str) -> str | None:
    path = evaluate_setting(Path(setting_dir_str))
    return str(path) if path else None


# ---------------------------------------------------------------------- #
# Evaluate all settings
# ---------------------------------------------------------------------- #

def discover_setting_dirs(
    results_root: Path,
    cfg: "BenchmarkConfig | None" = None,
) -> list[Path]:
    """Find setting directories (``model/DatasetNNN/strategy/seedN``).

    When *cfg* is provided, only directories matching the configured models,
    datasets, strategies, and seeds are returned.  Otherwise every setting
    directory found under *results_root* is returned.
    """
    if cfg is None:
        dirs = []
        for seed_dir in sorted(results_root.glob("*/Dataset*/*/seed*")):
            if seed_dir.is_dir():
                dirs.append(seed_dir)
        return dirs

    dirs: list[Path] = []
    for model_name in cfg.models:
        for ds_cfg in cfg.datasets:
            ds_dir = f"Dataset{ds_cfg.identifier:03d}"
            for strategy_name in cfg.prompt_strategies:
                for seed in cfg.seeds:
                    d = results_root / model_name / ds_dir / strategy_name / f"seed{seed}"
                    if d.is_dir():
                        dirs.append(d)
    return sorted(dirs)


def evaluate_all(
    results_root: Path,
    n_workers: int = 4,
    cfg: "BenchmarkConfig | None" = None,
) -> None:
    """Evaluate settings under *results_root*.

    When *cfg* is given only the settings matching the config are evaluated.
    """
    setting_dirs = discover_setting_dirs(results_root, cfg)
    logger.info(f"Found {len(setting_dirs)} settings to evaluate")

    if n_workers <= 1:
        for sd in setting_dirs:
            evaluate_setting(sd)
    else:
        with Pool(n_workers) as pool:
            pool.map(_eval_worker, [str(d) for d in setting_dirs])

    logger.info("Evaluation complete")
