"""Decoupled metric computation — runs after inference via multiprocessing."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
import pandas as pd

from loguru import logger

if TYPE_CHECKING:
    from interbench.config import BenchmarkConfig

from interbench.evaluation.metrics import dice_score, normalized_surface_distance
from interbench.io.datasets import binarize_gt
from interbench.io.loading import canonical_slice_counts, load_labels_native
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

    # NSD is optional (opt-in flag); only aggregate it when present.
    has_nsd = "nsd" in df.columns
    case_cols = ["dice", "predict_time_s", "n_x", "n_y", "n_z"] + (["nsd"] if has_nsd else [])
    df_case = df.groupby("case", sort=False)[case_cols].mean()
    if dataset_name in DATASET_NUM_CASES and strict:
        assert (
            len(df_case) == DATASET_NUM_CASES[dataset_name]
        ), f"Expected {DATASET_NUM_CASES[dataset_name]} cases, got {len(df_case)}"

    mean_img_dice = df_case["dice"].mean()
    mean_img_time = df_case["predict_time_s"].mean()
    mean_n_x = df_case["n_x"].mean()
    mean_n_y = df_case["n_y"].mean()
    mean_n_z = df_case["n_z"].mean()

    nsd_summary = (
        {"mean_nsd": df_case["nsd"].mean(), "mean_obj_nsd": df["nsd"].mean()} if has_nsd else {}
    )

    return {
        "n_cases": len(df_case),
        "mean_dice": mean_img_dice,
        "mean_time": mean_img_time,
        "mean_n_x": mean_n_x,
        "mean_n_y": mean_n_y,
        "mean_n_z": mean_n_z,
        **nsd_summary,
        "n_objects": len(df),
        "mean_obj_dice": mean_obj_dice,
        "mean_obj_time": mean_obj_time,
        "mean_obj_n_x": mean_obj_n_x,
        "mean_obj_n_y": mean_obj_n_y,
        "mean_obj_n_z": mean_obj_n_z,
    }


def evaluate_setting(setting_dir: Path, overwrite: bool = False) -> Path | None:
    """Compute metrics for every prediction in *setting_dir* (sequential).

    Handles both static results (``*_pred.nii.gz`` directly in the dir)
    and interactive results (``iter_N/*_pred.nii.gz`` subdirectories) and
    writes ``results.json`` into each evaluated directory.  This is the
    single-process path; :func:`evaluate_all` parallelizes over cases.

    Returns the last ``results.json`` written, or ``None`` if nothing was found.
    """
    written = _run_setting(Path(setting_dir), overwrite, map)
    return written[-1] if written else None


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


def _atomic_write_json(path: Path, payload) -> None:
    """Write *payload* to *path* atomically (temp file + ``os.replace``).

    A job killed mid-write must never leave a half-written ``results.json``
    that later looks "already evaluated" to :func:`_is_fully_evaluated` — the
    rename is atomic, so readers see either the old file or the complete new one.
    """
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _is_fully_evaluated(directory: Path) -> bool:
    """True only if *directory*'s ``results.json`` is complete and current.

    "Exists" is not enough: a truncated/corrupt file (job killed mid-write) or
    one written before all predictions were present would otherwise be treated
    as done forever.  We require the file to parse *and* to hold exactly one
    entry per ``*_pred.nii.gz`` currently in the directory; any mismatch means
    re-evaluate.
    """
    results_path = directory / "results.json"
    if not results_path.exists():
        return False
    try:
        with open(results_path) as f:
            cases = json.load(f).get("cases", [])
    except (json.JSONDecodeError, OSError):
        return False
    n_preds = sum(1 for _ in directory.glob("*_pred.nii.gz"))
    return len(cases) == n_preds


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
    _atomic_write_json(results_path, payload_results)
    _atomic_write_json(results_summary_path, payload_summary)

    iter_str = f" ({iteration})" if iteration is not None else ""
    logger.info(
        f"  Evaluated {model_name} on {dataset_name} with {strategy_name}{iter_str} ({payload_summary["n_cases"]} cases, {len(results)} objects):  DICE: {payload_summary["mean_dice"]*100:.4f}%"
    )
    return results_path


# ---------------------------------------------------------------------- #
# Per-case evaluation
# ---------------------------------------------------------------------- #
#
# The unit of parallel work is a *case file* (one ``gt_path``): a worker loads
# that GT once and evaluates every object (label) and — for interactive runs —
# every ``iter_N`` prediction that references it.  This bounds GT decompression
# to once per case per setting instead of once per (object x iteration), and
# uses native loading (no canonical reorient, no float upcast) throughout.
#
# A case task is ``(gt_path, [_Target, ...])``.

_TIMING_KEYS = ("set_image_time_s", "predict_time_s")


class _Target(NamedTuple):
    """One prediction to evaluate (pickled to the worker as-is across `spawn`)."""

    out_dir: str  # where this prediction's results.json is written
    pred_path: str
    stem: str
    label_id: int | list[int]
    case: str
    label_name: str
    times: dict  # only the timing fields carried through to the entry


def _make_target(out_dir: Path, pred_path: Path, meta: dict, stem: str) -> _Target:
    return _Target(
        out_dir=str(out_dir),
        pred_path=str(pred_path),
        stem=stem,
        label_id=_parse_label_id(meta["label_id"]),
        case=meta.get("case", stem),
        label_name=meta.get("label_name", ""),
        times={k: meta[k] for k in _TIMING_KEYS if k in meta},
    )


def _group_dir_preds(pred_dir: Path, out_dir: Path, groups: dict[str, list]) -> None:
    """Add every ``*_pred.nii.gz`` in *pred_dir* to *groups*, keyed by ``gt_path``.

    Predictions are written to *out_dir*'s ``results.json`` (equal to *pred_dir*
    for both static and interactive layouts).
    """
    for pred_path in sorted(pred_dir.glob("*_pred.nii.gz")):
        stem = pred_path.name.replace("_pred.nii.gz", "")
        meta_path = pred_dir / f"{stem}_meta.json"
        if not meta_path.exists():
            logger.warning(f"  Missing meta for {pred_path.name} in {pred_dir}, skipping")
            continue
        meta = load_json(meta_path)
        groups.setdefault(meta["gt_path"], []).append(
            _make_target(out_dir, pred_path, meta, stem)
        )


def _eval_case_worker(
    task: tuple[str, list],
    compute_nsd: bool = False,
    nsd_tolerance_mm: float = 2.0,
) -> list[tuple[str, str, dict]]:
    """Evaluate one case file: GT loaded once; each label binarized once.

    Targets are processed grouped by label so a label's mask and canonical
    slice counts are computed once and reused across its iterations, while only
    a single label mask is held in memory at a time — a many-label case would
    otherwise retain one full-volume mask per label simultaneously.

    When *compute_nsd* is set, the Normalised Surface Distance is added to each
    entry (opt-in: it runs two full-volume distance transforms per prediction).

    Returns ``[(out_dir, stem, entry), ...]``.
    """
    gt_path, targets = task
    gt_data, gt_orient, gt_spacing = load_labels_native(gt_path)

    # Group by label, preserving first-seen order, so each label is binarized
    # once and its mask reused across iterations then released before the next.
    by_label: dict = {}
    for target in targets:
        key = tuple(target.label_id) if isinstance(target.label_id, list) else target.label_id
        by_label.setdefault(key, []).append(target)

    out: list[tuple[str, str, dict]] = []
    for label_targets in by_label.values():
        label_id = label_targets[0].label_id
        gt_binary = binarize_gt(gt_data, label_id)
        n_x, n_y, n_z = canonical_slice_counts(gt_binary, gt_orient)
        for t in label_targets:
            pred_binary, _, _ = load_labels_native(t.pred_path)
            entry = {
                "case": t.case,
                "label_id": label_id,
                "label_name": t.label_name,
                "dice": dice_score(pred_binary, gt_binary),
                "n_x": n_x,
                "n_y": n_y,
                "n_z": n_z,
                **t.times,
            }
            if compute_nsd:
                entry["nsd"] = normalized_surface_distance(
                    pred_binary, gt_binary, gt_spacing, tolerance_mm=nsd_tolerance_mm
                )
            out.append((t.out_dir, t.stem, entry))
    return out


def _plan_setting(
    setting_dir: Path, overwrite: bool
) -> tuple[list[tuple], list[str], str | None]:
    """Return ``(case_tasks, out_dirs, skip_reason)`` for *setting_dir*.

    ``out_dirs`` is the ordered list of directories that will receive a
    ``results.json`` (the setting dir for static runs, each ``iter_N`` for
    interactive runs).  When ``case_tasks`` is empty there is nothing to do and
    ``skip_reason`` explains why (already evaluated vs. no predictions found);
    otherwise ``skip_reason`` is ``None``.
    """
    iter_dirs = sorted(setting_dir.glob("iter_*"))
    groups: dict[str, list] = {}

    if iter_dirs:
        to_eval = [d for d in iter_dirs if overwrite or not _is_fully_evaluated(d)]
        if not to_eval:
            return [], [], "already evaluated (all iter_*/results.json complete)"
        for d in to_eval:
            _group_dir_preds(d, d, groups)
        out_dirs = [str(d) for d in to_eval]
        if not groups:
            return [], [], f"no predictions found in {len(to_eval)} iter_* dir(s)"
    else:
        if _is_fully_evaluated(setting_dir) and not overwrite:
            return [], [], "already evaluated (results.json complete)"
        _group_dir_preds(setting_dir, setting_dir, groups)
        out_dirs = [str(setting_dir)]
        if not groups:
            return [], [], "no predictions found (no iter_* dirs and no *_pred.nii.gz)"

    return list(groups.items()), out_dirs, None


def _run_setting(
    setting_dir: Path,
    overwrite: bool,
    map_fn,
    compute_nsd: bool = False,
    nsd_tolerance_mm: float = 2.0,
) -> list[Path]:
    """Evaluate one setting, fanning its case tasks out through *map_fn*.

    Returns the ``results.json`` paths written (one per static setting, one per
    ``iter_N`` for interactive runs); empty when nothing needed evaluating.
    """
    tasks, out_dirs, skip_reason = _plan_setting(setting_dir, overwrite)
    if not tasks:
        if skip_reason and skip_reason.startswith("no predictions"):
            logger.warning(f"Skipping {setting_dir}: {skip_reason}")
        else:
            logger.info(f"Skipping {setting_dir}: {skip_reason}")
        return []

    worker = partial(
        _eval_case_worker, compute_nsd=compute_nsd, nsd_tolerance_mm=nsd_tolerance_mm
    )
    logger.info(f"Evaluating {setting_dir} ({len(tasks)} cases)")
    collected: dict[str, list[tuple[str, dict]]] = {od: [] for od in out_dirs}
    for res in map_fn(worker, tasks):
        for out_dir, stem, entry in res:
            collected[out_dir].append((stem, entry))

    written: list[Path] = []
    for out_dir in out_dirs:
        entries = sorted(collected[out_dir], key=lambda se: se[0])
        path = _write_results_json(Path(out_dir), [entry for _, entry in entries])
        if path is not None:
            written.append(path)
    return written


def _evaluate_dir(directory: Path, overwrite: bool = False, *args, **kwargs) -> Path | None:
    """Evaluate all ``*_pred.nii.gz`` in a single flat directory (sequential).

    Retained for :mod:`interbench.evaluation.evaluate_dirs`, which parallelizes
    across directories itself.  A flat directory has no ``iter_*`` subdirs, so
    this is just :func:`_run_setting` on the static layout.
    """
    written = _run_setting(Path(directory), overwrite, map)
    return written[-1] if written else None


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
    compute_nsd = cfg.compute_nsd if cfg is not None else False
    nsd_tolerance_mm = cfg.nsd_tolerance_mm if cfg is not None else 2.0
    logger.info(f"Found {len(setting_dirs)} settings to evaluate")
    if compute_nsd:
        logger.info(f"NSD enabled (tolerance {nsd_tolerance_mm} mm)")

    # Settings (and thus datasets) are processed sequentially; parallelism comes
    # from fanning out the *cases* within each setting.  This keeps only one
    # setting's data in flight and preserves the per-setting DICE logging, while
    # still saturating workers on datasets with many cases.
    if n_workers <= 1:
        for sd in setting_dirs:
            _run_setting(sd, overwrite, map, compute_nsd, nsd_tolerance_mm)
    else:
        # 'spawn' so workers start as clean processes — avoids inheriting the
        # parent's numpy/BLAS thread pools (which would give n_workers × N_threads
        # OS threads and duplicate copy-on-write memory pages via fork).  The pool
        # is created once and reused across settings; each setting drains its own
        # imap_unordered, so results.json is written only after that setting's
        # cases all finish.  maxtasksperchild recycles long-lived workers as a
        # backstop against allocator fragmentation over a full run.
        ctx = mp.get_context("spawn")
        with ctx.Pool(n_workers, maxtasksperchild=128) as pool:
            for sd in setting_dirs:
                _run_setting(sd, overwrite, pool.imap_unordered, compute_nsd, nsd_tolerance_mm)

    logger.info("Evaluation complete")
