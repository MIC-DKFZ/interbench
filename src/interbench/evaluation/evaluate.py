"""Decoupled metric computation — runs after inference via multiprocessing."""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
from typing import TYPE_CHECKING
import pandas as pd

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from interbench.config import BenchmarkConfig

from interbench.evaluation.metrics import dice_score
from interbench.io.datasets import binarize_gt
from interbench.io.loading import load_nifti_canonical
from interbench.io.saving import load_json
from interbench.evaluation.mappings import DATASET_NUM_OBJECTS, DATASET_NUM_CASES

# ---------------------------------------------------------------------- #
# Single setting
# ---------------------------------------------------------------------- #


def _case_means(cases: list[dict], dataset_name, strict=True) -> dict[str, float | int]:

    df = pd.DataFrame(cases)
    if dataset_name is not None and dataset_name in DATASET_NUM_OBJECTS and strict:
        assert (
            len(df) == DATASET_NUM_OBJECTS[dataset_name]
        ), f"Expected {DATASET_NUM_OBJECTS[dataset_name]} cases, got {len(df)}"
    mean_obj_dice = df["dice"].mean()
    mean_obj_time = df["predict_time_s"].mean()
    mean_obj_n_x = df["n_x"].mean()
    mean_obj_n_y = df["n_y"].mean()
    mean_obj_n_z = df["n_z"].mean()

    df_case = df.groupby("case", sort=False)[["dice", "predict_time_s", "n_x", "n_y", "n_z"]].mean()
    if dataset_name in DATASET_NUM_CASES and strict:
        assert (
            len(df_case) == DATASET_NUM_CASES[dataset_name]
        ), f"Expected {DATASET_NUM_CASES[dataset_name]} cases, got {len(df_case)}"

    mean_img_dice = df_case["dice"].mean()
    mean_img_time = df_case["predict_time_s"].mean()
    mean_n_x = df_case["n_x"].mean()
    mean_n_y = df_case["n_y"].mean()
    mean_n_z = df_case["n_z"].mean()

    return {
        "n_cases": len(df_case),
        "mean_dice": mean_img_dice,
        "mean_time": mean_img_time,
        "mean_n_x": mean_n_x,
        "mean_n_y": mean_n_y,
        "mean_n_z": mean_n_z,
        "n_objects": len(df),
        "mean_obj_dice": mean_obj_dice,
        "mean_obj_time": mean_obj_time,
        "mean_obj_n_x": mean_obj_n_x,
        "mean_obj_n_y": mean_obj_n_y,
        "mean_obj_n_z": mean_obj_n_z,
    }


def evaluate_setting(setting_dir: Path, overwrite: bool = False) -> Path | None:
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
        return _evaluate_interactive_setting(setting_dir, iter_dirs, overwrite=overwrite)

    return _evaluate_dir(setting_dir, overwrite=overwrite)


def _parse_label_id(raw_id: int | list[int]) -> int | list[int]:
    return [int(v) for v in raw_id] if isinstance(raw_id, list) else int(raw_id)


def _infer_model_dataset(directory: Path) -> tuple[str, str, str, str | None]:
    """Infer (model, dataset) from setting directory layout."""
    parts = directory.parts
    for i, part in enumerate(parts):
        if part.startswith("Dataset"):
            dataset = part
            model = parts[i - 1] if i > 0 else "unknown_model"
            strategy = parts[i + 1] if i + 1 < len(parts) else "unknown_strategy"
            iteration = parts[i + 3] if i + 3 < len(parts) else None
            return model, dataset, strategy, iteration
    return "unknown_model", "unknown_dataset", "unknown_strategy", None


def _write_results_json(directory: Path, results: list[dict]) -> Path | None:
    if not results:
        return None
    results_path = directory / "results.json"
    results_summary_path = directory / "results_summary.json"

    model_name, dataset_name, strategy_name, iteration = _infer_model_dataset(directory)

    payload_results = {
        "cases": results,
    }
    _summary = _case_means(results, None, strict=False)
    if iteration is not None:
        payload_summary = {
            "model": model_name,
            "dataset": dataset_name,
            "strategy": strategy_name,
            "iter": iteration,
            **_summary,
        }
    else:
        payload_summary = {
            "model": model_name,
            "dataset": dataset_name,
            "strategy": strategy_name,
            **_summary,
        }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(payload_results, f, indent=2)

    with open(results_summary_path, "w") as f:
        json.dump(payload_summary, f, indent=2)

    iter_str = f" ({iteration})" if iteration is not None else ""
    logger.info(
        f"  Evaluated {model_name} on {dataset_name} with {strategy_name}{iter_str} ({len(results)} cases):  DICE: {payload_summary["mean_dice"]*100:.4f}%"
    )
    return results_path


def _evaluate_dir(directory: Path, overwrite: bool = False, *args, **kwargs) -> Path | None:
    """Evaluate all ``*_pred.nii.gz`` in a single directory."""
    logger.info(f"Evaluating {directory}")
    pred_files = sorted(directory.glob("*_pred.nii.gz"))
    if not pred_files:
        return None

    results_path = directory / "results.json"
    if results_path.exists() and not overwrite:
        logger.debug(f"  Skip eval {directory} (results.json exists)")
        return results_path

    results: list[dict] = []

    for pred_path in pred_files:
        stem = pred_path.name.replace("_pred.nii.gz", "")
        meta_path = directory / f"{stem}_meta.json"
        if not meta_path.exists():
            logger.warning(f"  Missing meta for {pred_path.name}, skipping")
            continue

        meta = load_json(meta_path)
        gt_path_str = meta["gt_path"]
        raw_id = meta["label_id"]
        label_id = _parse_label_id(raw_id)

        # Static evaluation: avoid long-lived GT caches to keep worker memory bounded.
        gt_data, spacing, _, _ = load_nifti_canonical(gt_path_str)
        gt_binary = binarize_gt(gt_data, label_id)

        # Load prediction (saved in original orientation, reorient to canonical)
        pred_data, _, _, _ = load_nifti_canonical(pred_path)
        pred_binary = pred_data.astype(np.uint8)

        n_x = gt_binary.any(axis=(1, 2)).sum()
        n_y = gt_binary.any(axis=(0, 2)).sum()
        n_z = gt_binary.any(axis=(0, 1)).sum()

        # Metrics
        dsc = dice_score(pred_binary, gt_binary)
        # nsd = normalized_surface_distance(pred_binary, gt_binary, spacing, tolerance_mm=2.0)

        entry = {
            "case": meta.get("case", stem),
            "label_id": label_id,
            "label_name": meta.get("label_name", ""),
            "dice": dsc,
            "n_x": int(n_x),
            "n_y": int(n_y),
            "n_z": int(n_z),
            # "nsd": nsd,
        }
        # Pass through timing fields if present in meta
        for tkey in ("set_image_time_s", "predict_time_s"):
            if tkey in meta:
                entry[tkey] = meta[tkey]

        results.append(entry)

    if not results:
        return None

    return _write_results_json(directory, results)


def _evaluate_interactive_setting(
    setting_dir: Path,
    iter_dirs: list[Path],
    overwrite: bool = False,
) -> Path | None:
    """Evaluate interactive runs while reusing each case GT across iterations only.

    This keeps memory bounded: one case GT is loaded, used for all ``iter_N``
    predictions of that case, and then naturally released when moving on.
    """
    # Skip iterations that were already evaluated unless overwrite is enabled.
    iter_to_eval: list[Path] = []
    for d in iter_dirs:
        results_path = d / "results.json"
        if results_path.exists() and not overwrite:
            logger.debug(f"  Skip eval {d} (results.json exists)")
        else:
            iter_to_eval.append(d)

    if not iter_to_eval:
        return (iter_dirs[-1] / "results.json") if iter_dirs else None

    iter_pred_maps: dict[Path, dict[str, Path]] = {}
    all_stems: set[str] = set()
    for d in iter_to_eval:
        stem_map: dict[str, Path] = {}
        for p in sorted(d.glob("*_pred.nii.gz")):
            stem = p.name.replace("_pred.nii.gz", "")
            stem_map[stem] = p
            all_stems.add(stem)
        iter_pred_maps[d] = stem_map

    iter_results: dict[Path, list[dict]] = {d: [] for d in iter_to_eval}

    for stem in sorted(all_stems):
        source_meta: dict | None = None
        for d in iter_to_eval:
            if stem not in iter_pred_maps[d]:
                continue
            meta_path = d / f"{stem}_meta.json"
            if not meta_path.exists():
                logger.warning(f"  Missing meta for {stem}_pred.nii.gz in {d.name}, skipping")
                continue
            source_meta = load_json(meta_path)
            break

        if source_meta is None:
            continue

        gt_path_str = source_meta["gt_path"]
        gt_data, spacing, _, _ = load_nifti_canonical(gt_path_str)

        for d in iter_to_eval:
            pred_path = iter_pred_maps[d].get(stem)
            if pred_path is None:
                continue

            meta_path = d / f"{stem}_meta.json"
            if not meta_path.exists():
                logger.warning(f"  Missing meta for {pred_path.name}, skipping")
                continue

            meta = load_json(meta_path)
            raw_id = meta["label_id"]
            label_id = _parse_label_id(raw_id)
            gt_binary = binarize_gt(gt_data, label_id)

            # Load prediction (saved in original orientation, reorient to canonical)
            pred_data, _, _, _ = load_nifti_canonical(pred_path)
            pred_binary = pred_data.astype(np.uint8)

            dsc = dice_score(pred_binary, gt_binary)
            n_x = gt_binary.any(axis=(1, 2)).sum()
            n_y = gt_binary.any(axis=(0, 2)).sum()
            n_z = gt_binary.any(axis=(0, 1)).sum()
            entry = {
                "case": meta.get("case", stem),
                "label_id": label_id,
                "label_name": meta.get("label_name", ""),
                "dice": dsc,
                "n_x": int(n_x),
                "n_y": int(n_y),
                "n_z": int(n_z),
            }
            for tkey in ("set_image_time_s", "predict_time_s"):
                if tkey in meta:
                    entry[tkey] = meta[tkey]

            iter_results[d].append(entry)

    paths: list[Path] = []
    for d in iter_to_eval:
        p = _write_results_json(d, iter_results[d])
        if p is not None:
            paths.append(p)

    return paths[-1] if paths else None


# ---------------------------------------------------------------------- #
# Worker wrapper (picklable)
# ---------------------------------------------------------------------- #


def _eval_worker(args: tuple[str, bool]) -> str | None:
    setting_dir_str, overwrite = args
    path = evaluate_setting(Path(setting_dir_str), overwrite=overwrite)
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
    overwrite = cfg.overwrite if cfg is not None else False
    logger.info(f"Found {len(setting_dirs)} settings to evaluate")

    if n_workers <= 1:
        for sd in setting_dirs:
            evaluate_setting(sd, overwrite=overwrite)
    else:
        # Use 'spawn' so workers start as clean processes — avoids inheriting the
        # parent's numpy/BLAS thread pools (which would give n_workers × N_threads
        # OS threads and duplicate copy-on-write memory pages via fork).
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_workers, maxtasksperchild=16) as pool:
            tasks = [(str(d), overwrite) for d in setting_dirs]
            for _ in pool.imap_unordered(_eval_worker, tasks):
                pass

    logger.info("Evaluation complete")
