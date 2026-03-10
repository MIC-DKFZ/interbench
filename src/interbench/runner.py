"""Main benchmark runner.

Usage::

    python -m interbench.runner -c config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from loguru import logger

from interbench.config import BenchmarkConfig, load_config, get_results_root
from interbench.evaluation.metrics import dice_score, normalized_surface_distance
from interbench.io.datasets import (
    binarize_gt,
    get_dataset_path,
    get_image_gt_pairs,
    get_label_dict,
)
from interbench.io.loading import load_nifti_canonical
from interbench.io.saving import save_metrics, save_prediction, save_prompt
from interbench.models.registry import get_model
from interbench.prompts.strategies import get_strategy


# ---------------------------------------------------------------------- #
# Helpers
# ---------------------------------------------------------------------- #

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


# ---------------------------------------------------------------------- #
# Single-case evaluation
# ---------------------------------------------------------------------- #

def run_case(
    model,
    image_path: Path,
    gt_path: Path,
    label_id: int,
    label_name: str,
    strategy,
    seed: int,
    out_dir: Path,
    overwrite: bool,
    spacing_can: np.ndarray,
) -> dict | None:
    """Run a single (image, label, strategy, seed) evaluation.

    Returns the metrics dict, or ``None`` if skipped / already exists.
    """
    case = _case_stem(image_path)
    prefix = f"{case}_label{label_id}"
    metrics_path = out_dir / f"{prefix}_metrics.json"

    if metrics_path.exists() and not overwrite:
        logger.debug(f"  Skip {prefix} (exists)")
        return None

    # Load canonical data
    image_data, spacing, inv_transform, affine = load_nifti_canonical(image_path)
    gt_data, _, _, _ = load_nifti_canonical(gt_path)

    gt_binary = binarize_gt(gt_data, label_id)
    if gt_binary.sum() == 0:
        logger.info(f"  Skip {prefix} (empty GT)")
        return None

    # Generate prompt
    prompt = strategy.generate(gt_binary, seed=seed)
    if not model.supports(prompt):
        logger.warning(f"  Model {model.name} does not support prompt types {prompt.prompt_types}")
        return None

    # Set image and predict
    model.set_image(image_data, spacing, affine=affine, image_path=image_path)
    pred = model.predict(prompt)

    # Compute metrics
    dsc = dice_score(pred, gt_binary)
    nsd = normalized_surface_distance(pred, gt_binary, spacing, tolerance_mm=2.0)
    metrics = {
        "case": case,
        "label_id": label_id,
        "label_name": label_name,
        "dice": dsc,
        "nsd": nsd,
        "strategy": strategy.name,
        "seed": seed,
        "model": model.name,
    }

    # Save
    out_dir.mkdir(parents=True, exist_ok=True)
    save_metrics(metrics, metrics_path)
    save_prompt(prompt, out_dir / f"{prefix}_prompt.json")
    save_prediction(pred, affine, out_dir / f"{prefix}_pred.nii.gz")

    logger.info(f"  {prefix}  dice={dsc:.4f}  nsd={nsd:.4f}")
    return metrics


# ---------------------------------------------------------------------- #
# Main loop
# ---------------------------------------------------------------------- #

def run_benchmark(cfg: BenchmarkConfig) -> None:
    results_root = get_results_root()

    for model_name in cfg.models:
        logger.info(f"=== Model: {model_name} ===")
        model = get_model(model_name)

        for ds_cfg in cfg.datasets:
            ds_path = get_dataset_path(ds_cfg.identifier)
            label_dict = get_label_dict(ds_path, ds_cfg.excluded_labels)
            pairs = get_image_gt_pairs(ds_path)
            logger.info(f"  Dataset {ds_cfg.identifier}: {len(pairs)} images, {len(label_dict)} labels")

            if cfg.debug:
                pairs = pairs[:2]

            for strategy_name in cfg.prompt_strategies:
                strategy = get_strategy(strategy_name)

                # Check compatibility
                if not strategy.required_prompt_types & model.supported_prompt_types:
                    logger.info(f"  Skip strategy '{strategy_name}' (incompatible with {model_name})")
                    continue

                for seed in cfg.seeds:
                    out_dir = _result_dir(results_root, model_name, ds_cfg.identifier, strategy_name, seed)

                    for img_path, gt_path in pairs:
                        for label_name, label_id in label_dict.items():
                            run_case(
                                model=model,
                                image_path=img_path,
                                gt_path=gt_path,
                                label_id=label_id,
                                label_name=label_name,
                                strategy=strategy,
                                seed=seed,
                                out_dir=out_dir,
                                overwrite=cfg.overwrite,
                                spacing_can=None,  # computed inside run_case
                            )


# ---------------------------------------------------------------------- #
# CLI
# ---------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="interbench — interactive segmentation benchmark")
    parser.add_argument("-c", "--config", help="Path to YAML config file", default="configs/sam.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_benchmark(cfg)


if __name__ == "__main__":
    main()
