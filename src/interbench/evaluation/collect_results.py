from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from interbench.evaluation.mappings import DATASET_LEN

_DATASET_RE = re.compile(r"^Dataset\d+$")
_SEED_RE = re.compile(r"^seed\d+$")
_ITER_RE = re.compile(r"^iter[_-]?\d+$")
_RESULT_FILENAME = "results.json"


def load_json(path: Path) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"Failed to load JSON: {path}")
        print(f"Error: {e}")
        raise


def _iter_dirs(path: Path):
    with os.scandir(path) as it:
        entries = [entry for entry in it if entry.is_dir()]
    entries.sort(key=lambda e: e.name)
    return entries


def _iter_result_jsons(
    results_root: Path, include_iter: bool | None = None
) -> Iterator[tuple[Path, str, str, str, str, str | None]]:
    for model_entry in _iter_dirs(results_root):
        model = model_entry.name
        model_path = Path(model_entry.path)
        for dataset_entry in _iter_dirs(model_path):
            dataset = dataset_entry.name
            if not _DATASET_RE.match(dataset):
                continue
            dataset_path = Path(dataset_entry.path)
            for strategy_entry in _iter_dirs(dataset_path):
                strategy = strategy_entry.name
                strategy_path = Path(strategy_entry.path)
                for seed_entry in _iter_dirs(strategy_path):
                    seed = seed_entry.name
                    if not _SEED_RE.match(seed):
                        continue
                    seed_path = Path(seed_entry.path)
                    iter_entries = [
                        iter_entry
                        for iter_entry in _iter_dirs(seed_path)
                        if _ITER_RE.match(iter_entry.name)
                    ]
                    if iter_entries:
                        if include_iter is False:
                            continue
                        for iter_entry in iter_entries:
                            iter_path = Path(iter_entry.path)
                            result_json = iter_path / _RESULT_FILENAME
                            if result_json.is_file():
                                yield (result_json, model, dataset, strategy, seed, iter_entry.name)
                        continue

                    if include_iter is True:
                        continue
                    result_json = seed_path / _RESULT_FILENAME
                    if result_json.is_file():
                        yield (result_json, model, dataset, strategy, seed, None)


def _case_means(cases: list[dict]) -> tuple[float, float]:
    n_cases = len(cases)
    if n_cases == 0:
        return np.nan, np.nan
    dice_sum = 0.0
    time_sum = 0.0
    for case in cases:
        dice_sum += case["dice"]
        time_sum += case["predict_time_s"]
    return dice_sum / n_cases, time_sum / n_cases


def collect_results(results_root: Path) -> pd.DataFrame:
    records = []
    for result_json, model, dataset, strategy, _seed, _iter_name in _iter_result_jsons(
        results_root, include_iter=False
    ):

        result = load_json(result_json)
        n_cases = len(result["cases"])
        if dataset in DATASET_LEN and n_cases != DATASET_LEN[dataset]:
            logger.warning(
                f"{model} | {dataset} | {strategy}: expected {DATASET_LEN[dataset]}, got {n_cases}"
            )

        mean_dice, mean_time = _case_means(result["cases"])
        records.append(
            {
                "model": model,
                "dataset": dataset,
                "strategy": strategy,
                "n_cases": n_cases,
                "mean_dice": mean_dice,
                "mean_time": mean_time,
            }
        )
    return pd.DataFrame(records)


def collect_inter_results(results_root: Path) -> pd.DataFrame:
    records = []
    for result_json, model, dataset, strategy, _seed, iter_name in _iter_result_jsons(
        results_root, include_iter=True
    ):

        result = load_json(result_json)
        n_cases = len(result["cases"])
        if dataset in DATASET_LEN and n_cases != DATASET_LEN[dataset]:
            logger.warning(
                f"{model} | {dataset} | {strategy} | {iter_name}: expected {DATASET_LEN[dataset]}, got {n_cases}"
            )
            continue

        mean_dice, mean_time = _case_means(result["cases"])
        records.append(
            {
                "model": model,
                "dataset": dataset,
                "strategy": strategy,
                "iter": iter_name,
                "n_cases": n_cases,
                "mean_dice": mean_dice,
                "mean_time": mean_time,
            }
        )
    return pd.DataFrame(records)


def collect_results_pair(results_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    records_single = []
    records_inter = []
    for result_json, model, dataset, strategy, _seed, iter_name in _iter_result_jsons(
        results_root, include_iter=None
    ):
        result = load_json(result_json)
        n_cases = len(result["cases"])
        expected_len = DATASET_LEN.get(dataset)
        if expected_len is not None and n_cases != expected_len:
            if iter_name is None:
                logger.warning(
                    f"{model} | {dataset} | {strategy}: expected {expected_len}, got {n_cases}"
                )
            else:
                logger.warning(
                    f"{model} | {dataset} | {strategy} | {iter_name}: expected {expected_len}, got {n_cases}"
                )
                continue

        mean_dice, mean_time = _case_means(result["cases"])
        if iter_name is None:
            records_single.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "strategy": strategy,
                    "n_cases": n_cases,
                    "mean_dice": mean_dice,
                    "mean_time": mean_time,
                }
            )
        else:
            records_inter.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "strategy": strategy,
                    "iter": iter_name,
                    "n_cases": n_cases,
                    "mean_dice": mean_dice,
                    "mean_time": mean_time,
                }
            )
    return pd.DataFrame(records_single), pd.DataFrame(records_inter)


def process_results(results_root: Path, output_dir: Path | None = None, overwrite: bool = False):
    output_dir = output_dir if output_dir is not None else results_root
    output_dir.mkdir(parents=True, exist_ok=True)
    output_files = [
        output_dir / "summary.csv",
        output_dir / "summary_interactive.csv",
        output_dir / "dice_summary.csv",
        output_dir / "time_summary.csv",
        output_dir / "dice_summary_interactive.csv",
        output_dir / "time_summary_interactive.csv",
    ]
    existing = [p for p in output_files if p.exists()]
    if existing and not overwrite:
        names = ", ".join(p.name for p in existing)
        raise FileExistsError(
            f"Output file(s) already exist in {output_dir}. Use --overwrite to replace them: {names}"
        )

    logger.info("-- Collect Single + Interactive Prompt Results (single pass) --")
    df_summary, df_summary_inter = collect_results_pair(results_root)
    logger.info("-- Save Collected Single Prompt Results --")
    df_summary.to_csv(output_dir / "summary.csv", index=False)
    logger.info("-- Save Collected Interactive Prompt Results --")
    df_summary_inter.to_csv(output_dir / "summary_interactive.csv", index=False)

    if df_summary.empty:
        logger.info("-- No Single Prompt Results Found: writing empty summaries --")
        pd.DataFrame(columns=["model", "strategy", "mean"]).to_csv(
            output_dir / "dice_summary.csv", index=False
        )
        pd.DataFrame(columns=["model", "strategy", "mean"]).to_csv(
            output_dir / "time_summary.csv", index=False
        )
    else:
        logger.info("-- Process Single Prompt Results --")
        pivot_df_dice = df_summary.pivot_table(
            index=["model", "strategy"],
            columns="dataset",
            values="mean_dice",
        ).reset_index()
        dataset_cols = [c for c in pivot_df_dice.columns if c.startswith("Dataset")]
        if dataset_cols:
            pivot_df_dice["mean"] = pivot_df_dice[dataset_cols].mean(axis=1, skipna=True)
        else:
            pivot_df_dice["mean"] = np.nan
        pivot_df_dice = pivot_df_dice.round(4)
        logger.info("-- Save Single Prompt Dice Summary --")
        pivot_df_dice.to_csv(output_dir / "dice_summary.csv", index=False)

        pivot_df_time = df_summary.pivot_table(
            index=["model", "strategy"],
            columns="dataset",
            values="mean_time",
        ).reset_index()
        dataset_cols = [c for c in pivot_df_time.columns if c.startswith("Dataset")]
        if dataset_cols:
            pivot_df_time["mean"] = pivot_df_time[dataset_cols].mean(axis=1, skipna=True)
        else:
            pivot_df_time["mean"] = np.nan
        pivot_df_time = pivot_df_time.round(4)
        logger.info("-- Save Single Prompt Time Summary --")
        pivot_df_time.to_csv(output_dir / "time_summary.csv", index=False)

    if df_summary_inter.empty:
        logger.info("-- No Interactive Prompt Results Found: writing empty summaries --")
        pd.DataFrame(columns=["model", "strategy", "dataset"]).to_csv(
            output_dir / "dice_summary_interactive.csv", index=False
        )
        pd.DataFrame(columns=["model", "strategy", "dataset"]).to_csv(
            output_dir / "time_summary_interactive.csv", index=False
        )
    else:
        logger.info("-- Process Interactive Prompt Results --")
        pivot_df_inter_dice = df_summary_inter.pivot_table(
            index=["model", "strategy", "dataset"],
            columns="iter",
            values="mean_dice",
        ).reset_index()
        logger.info("-- Save Interactive Prompt Dice Summary --")
        pivot_df_inter_dice.to_csv(output_dir / "dice_summary_interactive.csv", index=False)

        pivot_df_inter_time = df_summary_inter.pivot_table(
            index=["model", "strategy", "dataset"],
            columns="iter",
            values="mean_time",
        ).reset_index()
        logger.info("-- Save Interactive Prompt Time Summary --")
        pivot_df_inter_time.to_csv(output_dir / "time_summary_interactive.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect interbench result JSON files into CSV summaries."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="Root directory containing model/dataset/strategy/seed result folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write CSV summaries (default: --results-root).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output CSV files.",
    )
    args = parser.parse_args()

    process_results(
        results_root=args.results_root,
        output_dir=args.output_dir,
        overwrite=args.overwrite,
    )
