"""Main benchmark runner.

Usage::

    python -m interbench run -c config.yaml
    python -m interbench evaluate -c config.yaml --workers 8
    python -m interbench pool --results-dir /path/to/results
    python -m interbench all -c config.yaml --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import hashlib

import numpy as np
import torch
from loguru import logger

from interbench.config import BenchmarkConfig, load_config, get_results_root
from interbench.io.datasets import (
    binarize_gt,
    expand_label_dict,
    get_dataset_path,
    get_image_gt_pairs,
    get_label_dict,
    get_modality,
)
from interbench.io.loading import load_nifti_canonical
from interbench.io.saving import ExportPool
from interbench.models.registry import _register_all, get_model
from interbench.strategies import get_strategy, InteractivePromptStrategy
from interbench.prompts.prompt_types import merge_prompts
from interbench.evaluation.metrics import dice_score

MAX_RS_SEED = 2**32 - 1
# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #


def _derive_case_seed(
    base_seed: int | None,
    dataset_id: int,
    strategy_name: str,
    case: str,
    label_id: int | list[int],
) -> int | None:
    if base_seed is None:
        return None
    label_key = ",".join(map(str, label_id)) if isinstance(label_id, list) else str(label_id)
    key = f"{base_seed}|{dataset_id}|{strategy_name}|{case}|{label_key}"
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    salt = int.from_bytes(digest, byteorder="little", signed=False)
    return (int(base_seed) + salt) % MAX_RS_SEED


def _result_dir(
    results_root: Path,
    model_name: str,
    dataset_id: int,
    strategy_name: str,
    seed: int,
) -> Path:
    return results_root / model_name / f"Dataset{dataset_id:03d}" / strategy_name / f"seed{seed}"


def _case_stem(image_path: Path) -> str:
    return image_path.name.replace("_0000.nii.gz", "")


def _label_prefix(label_id: int | list[int]) -> str:
    """Filename-safe prefix for a label ID (single int or grouped list)."""
    if isinstance(label_id, list):
        return f"label{label_id[0]}"
    return f"label{label_id}"


def _sync_time(device) -> float:
    """Return ``perf_counter`` after synchronising CUDA (if *device*, a string or ``torch.device``, is a GPU)."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def _as_binary(pred) -> np.ndarray:
    """The model's prediction as a 0/1 uint8 array (torch tensors are moved to the CPU first)."""
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    return (np.asarray(pred) > 0).astype(np.uint8)


# A model call is timed only after this much idle time. Measured with nnInteractive on GPU: right after other
# work in the process (exporting, prompt generation), a ~100 ms predict reads up to ~11 ms longer; 20 ms of idle
# time removes that (no change between 20 and 50 ms).
SETTLE_BEFORE_TIMING_S = 0.02


def load_model_timed(model_name: str, results_root: Path, run_info: dict):
    """Build a model and record its startup time, one JSON per job in ``<results>/startup_times/<model>/``.

    Startup = model construction: loading the weights and the library's own warm-up (e.g. nnInteractive's
    torch.compile pass), everything until the model takes an image. The Python imports of the model modules
    happen before (registry, untimed). The benchmark-only ``model.warmup()`` runs afterwards and is recorded
    separately; it keeps one-off costs out of the first target's timed ``set_image`` / ``predict``.
    """
    _register_all()
    t0 = time.perf_counter()  # nothing on the GPU yet; creating the CUDA context is part of the startup
    model = get_model(model_name)
    t1 = _sync_time(model.device)
    model.warmup()
    t2 = _sync_time(model.device)
    on_cuda = torch.cuda.is_available() and str(model.device).startswith("cuda")
    now = datetime.now()
    record = {
        "model": model_name,
        "startup_time_s": round(t1 - t0, 3),
        "benchmark_warmup_time_s": round(t2 - t1, 3),
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(model.device) if on_cuda else None,
        "job_id": next((os.environ[k] for k in ("SLURM_JOB_ID", "LSB_JOBID", "PBS_JOBID") if k in os.environ), None),
        "torch": torch.__version__,
        "started": now.isoformat(timespec="seconds"),
        **run_info,
    }
    out = results_root / "startup_times" / model_name / f"{record['host']}_{os.getpid()}_{now:%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))
    logger.info(f"  startup {t1 - t0:.1f}s, benchmark warm-up {t2 - t1:.1f}s ({record['gpu']})")
    return model


def model_geometry(model, native_grid: bool, spacing: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spacing and affine handed to the model. On a dataset with ``native_grid`` (config), a model that resamples to a
    fixed physical spacing gets a header claiming that spacing, so it runs on the native voxel grid.
    Prompts and predictions are in voxel space, so nothing else changes."""
    target = getattr(model, "resample_spacing", None)
    if target is None or not native_grid:
        return spacing, affine
    fake_affine = np.array(affine, dtype=float, copy=True)
    fake_affine[:3, :3] = np.diag(np.asarray(target, dtype=float))
    return np.asarray(target, dtype=float), fake_affine


@contextmanager
def _timed_section(exporter: ExportPool):
    """Park the export workers and let the machine settle before a timed model call."""
    with exporter.paused():
        time.sleep(SETTLE_BEFORE_TIMING_S)
        yield


def _pred_exists(out_dir: Path, case: str, label_id: int | list[int], strategy) -> bool:
    """Return True if the prediction for this case/label/strategy already exists.

    Interactive runs need every iteration: the export workers finish in parallel, so the last
    iteration can be on disk while an earlier one is still being written when a job is killed.
    """
    prefix = f"{case}_{_label_prefix(label_id)}"
    if strategy.is_interactive:
        stems = [out_dir / f"iter_{i}" for i in range(strategy.n_steps + 1)]
    else:
        stems = [out_dir]
    return all(
        (stem / f"{prefix}_pred.nii.gz").exists()
        and (stem / f"{prefix}_prompt.json").exists()
        and (stem / f"{prefix}_meta.json").exists()
        for stem in stems
    )


# ---------------------------------------------------------------------- #
# Static single-case inference (no metrics)
# ---------------------------------------------------------------------- #


def run_case(
    model,
    image_data: np.ndarray,
    gt_data: np.ndarray,
    spacing: np.ndarray,
    affine: np.ndarray,
    inv_transform,
    image_path: Path,
    gt_path: Path,
    label_id: int | list[int],
    label_name: str,
    strategy,
    seed: int,
    out_dir: Path,
    exporter: ExportPool,
) -> None:
    """Run a single static (image, label, strategy, seed) prediction.

    Saves prediction, prompt, and metadata — no metrics are computed here.
    The prediction is saved in the *original* image orientation via
    *inv_transform* so it aligns with the source image in any viewer.
    """
    case = _case_stem(image_path)
    prefix = f"{case}_{_label_prefix(label_id)}"
    pred_path = out_dir / f"{prefix}_pred.nii.gz"

    gt_binary = binarize_gt(gt_data, label_id)
    if gt_binary.sum() == 0:
        logger.info(f"  Skip {prefix} (empty GT)")
        return

    prompt = strategy.generate(gt_binary, seed=seed)
    if not model.supports(prompt):
        logger.warning(f"  Model {model.name} does not support prompt types {prompt.prompt_types}")
        return

    # every model gets its own C-contiguous copy of the volume, made outside the timed call
    image_for_model = np.array(image_data, order="C")
    with _timed_section(exporter):
        t0 = _sync_time(model.device)
        model.set_image(image_for_model, spacing, affine=affine, image_path=image_path)
        t1 = _sync_time(model.device)
    with _timed_section(exporter):
        t_pred_start = _sync_time(model.device)
        pred, _ = model.predict(prompt)
        t2 = _sync_time(model.device)
    pred = _as_binary(pred)

    meta = {
        "case": case,
        "label_id": label_id,
        "label_name": label_name,
        "gt_path": str(gt_path),
        "seed": seed,
        "set_image_time_s": round(t1 - t0, 6),
        "predict_time_s": round(t2 - t_pred_start, 6),
    }
    exporter.submit(
        pred,
        inv_transform,
        pred_path,
        {out_dir / f"{prefix}_prompt.json": prompt.to_json(), out_dir / f"{prefix}_meta.json": meta},
    )
    logger.info(f"  {prefix}  queued  set_image={t1-t0:.2f}s  predict={t2-t_pred_start:.2f}s")


# ---------------------------------------------------------------------- #
# Interactive single-case inference
# ---------------------------------------------------------------------- #


def _save_iter(
    pred,
    inv_transform,
    accumulated_prompt,
    case,
    label_id,
    label_name,
    gt_path,
    iter_dir,
    prefix,
    seed,
    exporter,
    *,
    set_image_time_s=None,
    predict_time_s=None,
):
    """Queue one iteration's prediction, prompt, and metadata for export."""
    meta = {
        "case": case,
        "label_id": label_id,
        "label_name": label_name,
        "gt_path": str(gt_path),
        "seed": seed,
    }
    if set_image_time_s is not None:
        meta["set_image_time_s"] = set_image_time_s
    if predict_time_s is not None:
        meta["predict_time_s"] = predict_time_s
    # submit copies pred, so the model may reuse its output buffer (nnInteractive does)
    exporter.submit(
        pred,
        inv_transform,
        iter_dir / f"{prefix}_pred.nii.gz",
        {
            iter_dir / f"{prefix}_prompt.json": accumulated_prompt.to_json(),
            iter_dir / f"{prefix}_meta.json": meta,
        },
    )


def run_case_interactive(
    model,
    image_data: np.ndarray,
    gt_data: np.ndarray,
    spacing: np.ndarray,
    affine: np.ndarray,
    inv_transform,
    image_path: Path,
    gt_path: Path,
    label_id: int | list[int],
    label_name: str,
    strategy: InteractivePromptStrategy,
    seed: int,
    out_dir: Path,
    exporter: ExportPool,
) -> None:
    """Run interactive refinement: initial prompt + *n_steps* corrective clicks.

    Saves per-iteration predictions into ``iter_0/``, ``iter_1/``, …, ``iter_N/``.
    """
    case = _case_stem(image_path)
    prefix = f"{case}_{_label_prefix(label_id)}"
    n_steps = strategy.n_steps

    gt_binary = binarize_gt(gt_data, label_id)
    if gt_binary.sum() == 0:
        logger.info(f"  Skip {prefix} (empty GT)")
        return

    # Step 0: initial prompt
    initial_prompt = strategy.generate(gt_binary, seed=seed)
    if not model.supports(initial_prompt):
        logger.warning(
            f"  Model {model.name} does not support prompt types {initial_prompt.prompt_types}"
        )
        return

    # every model gets its own C-contiguous copy of the volume, made outside the timed call
    image_for_model = np.array(image_data, order="C")
    with _timed_section(exporter):
        t0 = _sync_time(model.device)
        model.set_image(image_for_model, spacing, affine=affine, image_path=image_path)
        t1 = _sync_time(model.device)
        set_image_t = round(t1 - t0, 6)

    with _timed_section(exporter):
        t_pred_start = _sync_time(model.device)
        prev_pred, prev_logits = model.predict(initial_prompt)
        t_pred_end = _sync_time(model.device)
        predict_t = round(t_pred_end - t_pred_start, 6)

    prev_pred = _as_binary(prev_pred)
    if isinstance(prev_logits, torch.Tensor):
        prev_logits = prev_logits.detach().cpu().numpy()

    accumulated_prompt = initial_prompt
    _save_iter(
        prev_pred,
        inv_transform,
        accumulated_prompt,
        case,
        label_id,
        label_name,
        gt_path,
        out_dir / "iter_0",
        prefix,
        seed=seed,
        exporter=exporter,
        set_image_time_s=set_image_t,
        predict_time_s=predict_t,
    )

    dsc = dice_score(prev_pred, gt_binary)
    logger.info(
        f"  {prefix} iter_0 dice={dsc:.4f}  set_image={set_image_t:.2f}s  predict={predict_t:.2f}s"
    )

    # Steps 1..n_steps: corrective prompts
    for step in range(1, n_steps + 1):
        if dsc >= 1.0:
            # Perfect — pad remaining iterations
            for s in range(step, n_steps + 1):
                _save_iter(
                    prev_pred,
                    inv_transform,
                    accumulated_prompt,
                    case,
                    label_id,
                    label_name,
                    gt_path,
                    out_dir / f"iter_{s}",
                    prefix,
                    seed=seed,
                    exporter=exporter,
                    set_image_time_s=set_image_t,
                    predict_time_s=0.0,
                )
            break

        step_seed = (seed + 1000 + step) % MAX_RS_SEED if seed is not None else None
        correction = strategy.generate_correction(prev_pred, gt_binary, seed=step_seed)
        if not correction.prompt_types:
            # No corrective prompts available (e.g. no FN left for foreground-only boxes)
            for s in range(step, n_steps + 1):
                _save_iter(
                    prev_pred,
                    inv_transform,
                    accumulated_prompt,
                    case,
                    label_id,
                    label_name,
                    gt_path,
                    out_dir / f"iter_{s}",
                    prefix,
                    seed=seed,
                    exporter=exporter,
                    set_image_time_s=set_image_t,
                    predict_time_s=0.0,
                )
            break
        accumulated_prompt = merge_prompts(accumulated_prompt, correction)
        accumulated_prompt.mask = prev_logits

        with _timed_section(exporter):
            t_pred_start = _sync_time(model.device)
            prev_pred, prev_logits = model.predict(accumulated_prompt)
            t_pred_end = _sync_time(model.device)
            predict_t = round(t_pred_end - t_pred_start, 6)
        prev_pred = _as_binary(prev_pred)
        if isinstance(prev_logits, torch.Tensor):
            prev_logits = prev_logits.detach().cpu().numpy()

        _save_iter(
            prev_pred,
            inv_transform,
            accumulated_prompt,
            case,
            label_id,
            label_name,
            gt_path,
            out_dir / f"iter_{step}",
            prefix,
            seed=seed,
            exporter=exporter,
            set_image_time_s=set_image_t,
            predict_time_s=predict_t,
        )

        dsc = dice_score(prev_pred, gt_binary)
        logger.info(f"  {prefix} iter_{step} dice={dsc:.4f}  predict={predict_t:.2f}s")


# ---------------------------------------------------------------------- #
# Main benchmark loop
# ---------------------------------------------------------------------- #


def run_benchmark(
    cfg: BenchmarkConfig,
    results_root: Path | None = None,
    datasets: list[int] | None = None,
    part: int = 0,
    nparts: int = 1,
    export_workers: int = 6,
    export_queue: int = 4,
) -> None:

    if nparts < 1:
        raise ValueError(f"nparts must be >= 1, got {nparts}")
    if not (0 <= part < nparts):
        raise ValueError(f"part must be in [0, {nparts}), got {part}")

    if datasets is not None:
        unknown = sorted(set(datasets) - {d.identifier for d in cfg.datasets})
        if unknown:
            raise ValueError(f"--datasets {unknown} not in the config's datasets {[d.identifier for d in cfg.datasets]}")

    results_root = results_root if results_root is not None else get_results_root()

    # Before any model is loaded: the pool forks its workers, which must happen before CUDA is initialized
    exporter = ExportPool(n_workers=export_workers, max_queued=export_queue)
    try:
        _run_models(cfg, results_root, datasets, part, nparts, exporter)
    finally:
        # Also on errors, so that every prediction produced so far reaches the disk
        exporter.close()


def _run_models(
    cfg: BenchmarkConfig,
    results_root: Path,
    datasets: list[int] | None,
    part: int,
    nparts: int,
    exporter: ExportPool,
) -> None:
    for model_name in cfg.models:
        logger.info(f"=== Model: {model_name} ===")
        model = load_model_timed(
            model_name,
            results_root,
            {"datasets": datasets, "part": part, "nparts": nparts, "strategies": list(cfg.prompt_strategies)},
        )

        for ds_cfg in cfg.datasets:
            if datasets is not None and ds_cfg.identifier not in datasets:
                continue

            ds_path = get_dataset_path(ds_cfg.identifier)
            label_dict = get_label_dict(ds_path, ds_cfg.excluded_labels)
            model.modality = get_modality(ds_path)
            pairs = get_image_gt_pairs(ds_path)
            if nparts > 1:
                pairs = sorted(pairs, key=lambda p: _case_stem(p[0]))[part::nparts]

            logger.info(
                f"  Dataset {ds_cfg.identifier}: {len(pairs)} images"
                f"{f' (shard {part}/{nparts})' if nparts > 1 else ''}, "
                f"{len(label_dict)} labels"
            )

            if cfg.debug:
                pairs = pairs[:1]

            for strategy_name in cfg.prompt_strategies:
                strategy = get_strategy(strategy_name)

                if strategy.prompt_dim != model.dim:
                    logger.info(
                        f"  Skip strategy '{strategy_name}' (dim {strategy.prompt_dim}D incompatible with {model_name} {model.dim}D)"
                    )
                    continue

                if not strategy.required_prompt_types <= model.supported_prompt_types:
                    missing = sorted(strategy.required_prompt_types - model.supported_prompt_types)
                    logger.info(
                        f"  Skip strategy '{strategy_name}' ({model_name} does not support {missing})"
                    )
                    continue

                for seed in cfg.seeds:
                    out_dir = _result_dir(
                        results_root, model_name, ds_cfg.identifier, strategy_name, seed
                    )

                    for img_path, gt_path in pairs:
                        case = _case_stem(img_path)

                        # Load image and GT once per case
                        image_data, spacing, inv_transform, affine = load_nifti_canonical(img_path)
                        gt_data, gt_spacing, gt_inv_transform, gt_affine = load_nifti_canonical(gt_path)

                        if image_data.shape != gt_data.shape:
                            raise ValueError(
                                f"{case}: image shape {image_data.shape} and label shape {gt_data.shape} differ "
                                f"({img_path}, {gt_path})"
                            )
                        # Image and label share the voxel grid but disagree on its geometry
                        # (e.g. Dataset081: the image header declares 0.21 mm voxels but carries
                        # an identity affine, the label is consistent at 0.21 mm). Trust the
                        # label, so models get the true spacing and predictions overlay the GT.
                        if not (np.allclose(spacing, gt_spacing) and np.allclose(affine, gt_affine)):
                            logger.warning(
                                f"  {case}: image geometry (spacing {np.round(spacing, 4).tolist()}) "
                                f"differs from label (spacing {np.round(gt_spacing, 4).tolist()}); "
                                f"using the label's"
                            )
                            spacing, inv_transform, affine = gt_spacing, gt_inv_transform, gt_affine
                        spacing, affine = model_geometry(model, ds_cfg.native_grid, spacing, affine)

                        # Expand grouped instance labels into individual
                        # instances that are actually present in this GT.
                        instances = expand_label_dict(label_dict, gt_data)

                        # Skip if all instances are already predicted
                        pending = [
                            (label_name, label_id)
                            for label_name, label_id in instances
                            if cfg.overwrite or not _pred_exists(out_dir, case, label_id, strategy)
                        ]
                        if not pending:
                            logger.debug(f"  Skip {case} (all labels exist)")
                            continue

                        for label_name, label_id in pending:
                            case_seed = _derive_case_seed(
                                seed, ds_cfg.identifier, strategy_name, case, label_id
                            )
                            if strategy.is_interactive:
                                run_case_interactive(
                                    model=model,
                                    image_data=image_data,
                                    gt_data=gt_data,
                                    spacing=spacing,
                                    affine=affine,
                                    inv_transform=inv_transform,
                                    image_path=img_path,
                                    gt_path=gt_path,
                                    label_id=label_id,
                                    label_name=label_name,
                                    strategy=strategy,
                                    seed=case_seed,
                                    out_dir=out_dir,
                                    exporter=exporter,
                                )
                            else:
                                run_case(
                                    model=model,
                                    image_data=image_data,
                                    gt_data=gt_data,
                                    spacing=spacing,
                                    affine=affine,
                                    inv_transform=inv_transform,
                                    image_path=img_path,
                                    gt_path=gt_path,
                                    label_id=label_id,
                                    label_name=label_name,
                                    strategy=strategy,
                                    seed=case_seed,
                                    out_dir=out_dir,
                                    exporter=exporter,
                                )
                            # benchmark: free the target's state outside the timed calls
                            model.release()


# ---------------------------------------------------------------------- #
# CLI
# ---------------------------------------------------------------------- #


def _cmd_run(args) -> None:
    cfg = load_config(args.config)
    results_root = Path(args.results_dir) if args.results_dir else None
    run_benchmark(
        cfg,
        results_root=results_root,
        datasets=args.datasets,
        part=args.part,
        nparts=args.nparts,
        export_workers=args.export_workers,
        export_queue=args.export_queue,
    )


def _cmd_evaluate(args) -> None:
    from interbench.evaluation.evaluate import evaluate_all

    cfg = load_config(args.config) if args.config else None
    results_root = Path(args.results_dir) if args.results_dir else get_results_root()
    evaluate_all(results_root, n_workers=args.workers, cfg=cfg, overwrite=args.overwrite)


def _cmd_pool(args) -> None:
    from interbench.evaluation.collect_results import process_results

    results_root = Path(args.results_dir) if args.results_dir else get_results_root()
    include = None
    if args.recipes:
        from interbench.jobs import expand, load_recipes

        cells = {(j.model, f"Dataset{j.dataset:03d}", j.strategy)
                 for j in expand(load_recipes(Path(args.recipes)), args.select, unique=False)}
        include = lambda model, dataset, strategy: (model, dataset, strategy) in cells  # noqa: E731
    output_dir = Path(args.output_dir) if args.output_dir else None
    process_results(results_root, output_dir=output_dir, overwrite=args.overwrite, include=include)


def _cmd_objects(args) -> None:
    from interbench.evaluation.export_objects import export_objects

    results_root = Path(args.results_dir) if args.results_dir else get_results_root()
    df = export_objects(results_root, Path(args.out), datasets=args.datasets, models=args.models)
    logger.info(f"Wrote {len(df)} rows to {args.out}")


def _cmd_jobs(args) -> None:
    from interbench.jobs import write_jobs

    jobs = write_jobs(Path(args.recipes), Path(args.out), args.select, args.results_dir,
                      Path(args.parts) if args.parts else None, Path(args.profile) if args.profile else None)
    logger.info(f"Wrote {len(jobs)} jobs to {args.out}")


def _cmd_fetch_upstream(args) -> None:
    from interbench.models.upstream import main as fetch_upstream

    fetch_upstream(args.names)


def _cmd_plot(args) -> None:
    from interbench.plotting import plot_all

    written = plot_all(Path(args.summaries), Path(args.out))
    logger.info(f"Wrote {len(written)} plots and tables to {args.out}")


def _cmd_all(args) -> None:
    from interbench.evaluation.evaluate import evaluate_all
    from interbench.evaluation.collect_results import process_results

    cfg = load_config(args.config)
    results_root = get_results_root()
    logger.info("=== Phase 1: Inference ===")
    run_benchmark(cfg)
    logger.info("=== Phase 2: Evaluation ===")
    evaluate_all(results_root, n_workers=args.workers, cfg=cfg)
    logger.info("=== Phase 3: Pooling ===")
    process_results(results_root, overwrite=args.overwrite_summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description="interbench — interactive segmentation benchmark")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Run inference (save predictions only)")
    p_run.add_argument("-c", "--config", required=True)
    p_run.add_argument("--results-dir", default=None, help="Override INTERBENCH_RESULTS")

    p_run.add_argument(
        "--datasets",
        type=int,
        nargs="+",
        default=None,
        help="Restrict to these dataset identifiers (subset of the config). Default: all.",
    )
    p_run.add_argument(
        "--part",
        type=int,
        default=0,
        help="Case shard index in [0, nparts) for cluster splitting. Default: 0.",
    )
    p_run.add_argument(
        "--nparts",
        type=int,
        default=1,
        help="Split each dataset's cases into this many strided shards. Default: 1 (no split).",
    )
    p_run.add_argument(
        "--export-workers",
        type=int,
        default=6,
        help="Worker processes that write predictions; paused during timed model calls. "
        "0 writes synchronously. Default: 6.",
    )
    p_run.add_argument(
        "--export-queue",
        type=int,
        default=4,
        help="Predictions that may wait for a free export worker before the run blocks "
        "(bounds RAM). Default: 4.",
    )

    p_run.set_defaults(func=_cmd_run)

    p_eval = sub.add_parser("evaluate", help="Compute metrics from saved predictions")
    p_eval.add_argument("-c", "--config", default=None,
                        help="Evaluate only the settings of this config (default: every setting in the results folder)")
    p_eval.add_argument("--results-dir", default=None, help="Override INTERBENCH_RESULTS")
    p_eval.add_argument("--workers", type=int, default=4)
    p_eval.add_argument("--overwrite", action="store_true",
                        help="Evaluate again settings that already have results (e.g. after changing the NSD settings); "
                        "predictions are kept")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_pool = sub.add_parser("pool", help="Aggregate results into summary CSVs")
    p_pool.add_argument("--results-dir", default=None, help="Override INTERBENCH_RESULTS")
    p_pool.add_argument("--overwrite", action="store_true", help="Overwrite existing summary CSVs")
    p_pool.add_argument("--output-dir", default=None, help="Write the summaries here (default: the results folder)")
    p_pool.add_argument("--recipes", default=None, help="Pool only the runs of these recipes (see interbench jobs)")
    p_pool.add_argument("--select", nargs="+", default=None, help="With --recipes: only these recipes")
    p_pool.set_defaults(func=_cmd_pool)

    p_obj = sub.add_parser("objects", help="Export the per-object results (results.json) as one table")
    p_obj.add_argument("--results-dir", default=None, help="Override INTERBENCH_RESULTS")
    p_obj.add_argument("--out", required=True, help="Output table (.csv, .tsv, optionally .gz)")
    p_obj.add_argument("--datasets", type=int, nargs="+", default=None, help="Only these dataset identifiers")
    p_obj.add_argument("--models", nargs="+", default=None, help="Only these models")
    p_obj.set_defaults(func=_cmd_objects)

    p_jobs = sub.add_parser("jobs", help="Write configs and one run command per job from a recipe file")
    p_jobs.add_argument("--recipes", required=True, help="Recipe file (see interbench.jobs)")
    p_jobs.add_argument("--out", required=True, help="Output folder for configs/, jobs.txt, jobs.tsv (and submit.sh)")
    p_jobs.add_argument("--select", nargs="+", default=None, help="Only these recipes (default: all)")
    p_jobs.add_argument("--results-dir", default=None, help="Results folder passed to every job")
    p_jobs.add_argument("--parts", default=None, help="YAML mapping dataset id -> number of case shards (default 1)")
    p_jobs.add_argument("--profile", default=None, help="Cluster profile; wraps the commands for its scheduler")
    p_jobs.set_defaults(func=_cmd_jobs)

    p_plot = sub.add_parser("plot", help="Standard plots from the summaries of interbench pool")
    p_plot.add_argument("--summaries", required=True, help="Folder with the CSVs written by interbench pool")
    p_plot.add_argument("--out", required=True)
    p_plot.set_defaults(func=_cmd_plot)

    p_up = sub.add_parser("fetch-upstream", help="Fetch the upstream code of the methods at their pinned commits")
    p_up.add_argument("names", nargs="*", help="Only these (default: all; see interbench.models.upstream)")
    p_up.set_defaults(func=_cmd_fetch_upstream)

    p_all = sub.add_parser("all", help="Run inference + evaluate + pool")
    p_all.add_argument("-c", "--config", required=True)
    p_all.add_argument("--workers", type=int, default=4)
    p_all.add_argument(
        "--overwrite-summaries",
        action="store_true",
        help="Overwrite existing summary CSVs during the pooling phase",
    )
    p_all.set_defaults(func=_cmd_all)

    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
