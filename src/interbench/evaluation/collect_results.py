from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from loguru import logger
from natsort import natsorted

_DATASET_RE = re.compile(r"^Dataset\d+$")
_SEED_RE = re.compile(r"^seed\d+$")
_ITER_RE = re.compile(r"^iter[_-]?\d+$")
_RESULT_FILENAME = "results_summary.json"


def load_json(path: Path) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"Failed to load JSON: {path}")
        print(f"Error: {e}")
        raise


def write_json(path: Path, data: dict[str, Any]) -> None:
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"Failed to write JSON: {path}")
        print(f"Error: {e}")
        raise


def _iter_dirs(path: Path):
    with os.scandir(path) as it:
        entries = [entry for entry in it if entry.is_dir()]
    return natsorted(entries, key=lambda e: e.name)
    # entries.sort(key=lambda e: e.name)
    # return entries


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


def _add_auc(wide: pd.DataFrame, iter_cols: list[str]) -> pd.DataFrame:
    """Area under the refinement curve: the mean Dice over the initial prediction
    and the ten corrections (iter_0 ... iter_10), all steps weighted equally.

    A curve missing any step gets NaN rather than a mean over the steps that are
    there, so an incomplete run cannot pass for a finished one.

    Also used by ``import_iteration_types``, which writes the four imported
    interaction-type curves to ``dice_summary_interactive_dense_iteration_types.csv``.
    That file is a one-off copy: after changing this function, re-run
    ``python -m interbench.evaluation.import_iteration_types --overwrite`` or its
    AUC will disagree with the collected summaries.
    """
    wide = wide.copy()
    wide["auc"] = wide[iter_cols].mean(axis=1, skipna=False)
    return wide


def _interactive_wide_summary(
    df_summary_inter: pd.DataFrame, value_col: str, with_auc: bool = False
) -> pd.DataFrame:
    """Pivot interactive results into one row per dataset/strategy/seed with iter columns."""
    iter_cols = [f"iter_{i}" for i in range(11)]
    base_cols = ["model", "dataset", "strategy", "seed", "n_cases"]
    extra_cols = ["auc"] if with_auc else []

    if df_summary_inter.empty:
        return pd.DataFrame(columns=base_cols + iter_cols + extra_cols)

    grouped = df_summary_inter.groupby(
        ["model", "dataset", "strategy", "seed", "n_cases", "iter"], as_index=False
    )[value_col].mean()

    wide = grouped.pivot_table(
        index=base_cols,
        columns="iter",
        values=value_col,
        aggfunc="mean",
    ).reset_index()

    wide.columns.name = None
    wide = wide.rename(columns={f"iter_{i}": f"iter_{i}" for i in range(11)})
    for col in iter_cols:
        if col not in wide.columns:
            wide[col] = np.nan

    wide = wide[base_cols + iter_cols]
    # Before rounding, so the AUC is taken from the unrounded curve.
    if with_auc:
        wide = _add_auc(wide, iter_cols)
    return wide.round(4)


def _interactive_model_summary(
    df_summary_inter: pd.DataFrame, value_col: str, with_auc: bool = False
) -> pd.DataFrame:
    """Aggregate interactive results across datasets for each model/strategy/seed/iteration."""
    iter_cols = [f"iter_{i}" for i in range(11)]
    base_cols = ["model", "strategy", "seed", "n_datasets"]
    extra_cols = ["auc"] if with_auc else []

    if df_summary_inter.empty:
        return pd.DataFrame(columns=base_cols + iter_cols + extra_cols)

    per_dataset = df_summary_inter.groupby(
        ["model", "dataset", "strategy", "seed", "iter"], as_index=False
    )[value_col].mean()

    n_datasets = (
        per_dataset.groupby(["model", "strategy", "seed"], as_index=False)["dataset"]
        .nunique()
        .rename(columns={"dataset": "n_datasets"})
    )

    aggregated = (
        per_dataset.groupby(["model", "strategy", "seed", "iter"], as_index=False)[value_col]
        .mean()
        .merge(n_datasets, on=["model", "strategy", "seed"], how="left")
    )

    wide = aggregated.pivot_table(
        index=base_cols,
        columns="iter",
        values=value_col,
        aggfunc="mean",
    ).reset_index()
    wide.columns.name = None
    for col in iter_cols:
        if col not in wide.columns:
            wide[col] = np.nan

    wide = wide[base_cols + iter_cols]
    # The mean over steps commutes with the mean over datasets, so for complete
    # curves this equals the mean of the per-dataset AUCs.
    if with_auc:
        wide = _add_auc(wide, iter_cols)
    return wide.round(4)


def collect_results_pair(results_root: Path, include=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect every results_summary.json; ``include(model, dataset, strategy)`` optionally selects the settings."""
    records_single = []
    records_inter = []
    for result_json, model, dataset, strategy, seed_dir, iter_name in _iter_result_jsons(
        results_root, include_iter=None
    ):
        if include is not None and not include(model, dataset, strategy):
            continue
        record_i = load_json(result_json)
        # The model folder is authoritative: results_summary.json keeps the name the
        # folder had when it was evaluated, which is stale after a folder is renamed.
        record_i["model"] = model
        # The seed directory is the configured run seed. Keep it separate from
        # any per-case derived seed that may be stored in metadata.
        record_i["seed"] = int(seed_dir.removeprefix("seed"))
        if "iter" in record_i:
            records_inter.append(record_i)
        else:
            records_single.append(record_i)
    return pd.DataFrame(records_single), pd.DataFrame(records_inter)


def process_results(results_root: Path, output_dir: Path | None = None, overwrite: bool = False, include=None):
    output_dir = output_dir if output_dir is not None else results_root
    output_dir.mkdir(parents=True, exist_ok=True)
    output_files = [
        output_dir / "summary.csv",
        output_dir / "dice_summary.csv",
        output_dir / "time_summary.csv",
        output_dir / "dice_summary_interactive.csv",
        output_dir / "time_summary_interactive.csv",
        output_dir / "dice_summary_interactive_dense.csv",
        output_dir / "time_summary_interactive_dense.csv",
    ]
    existing = [p for p in output_files if p.exists()]
    if existing and not overwrite:
        names = ", ".join(p.name for p in existing)
        raise FileExistsError(
            f"Output file(s) already exist in {output_dir}. Use --overwrite to replace them: {names}"
        )

    logger.info("-- Collect Single + Interactive Prompt Results (single pass) --")
    df_summary, df_summary_inter = collect_results_pair(results_root, include)
    logger.info("-- Save Collected Single Prompt Results --")
    df_summary.to_csv(output_dir / "summary.csv", index=False)

    if df_summary.empty:
        logger.info("-- No Single Prompt Results Found: writing empty summaries --")
        pd.DataFrame(columns=["model", "strategy", "seed", "mean"]).to_csv(
            output_dir / "dice_summary.csv", index=False
        )
        pd.DataFrame(columns=["model", "strategy", "seed", "mean"]).to_csv(
            output_dir / "time_summary.csv", index=False
        )
    else:
        logger.info("-- Process Single Prompt Results --")
        pivot_df_dice = df_summary.pivot_table(
            index=["model", "strategy", "seed"],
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
            index=["model", "strategy", "seed"],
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
        empty_cols = ["model", "dataset", "strategy", "seed", "n_cases"] + [f"iter_{i}" for i in range(6)]
        pd.DataFrame(columns=empty_cols + ["auc"]).to_csv(
            output_dir / "dice_summary_interactive.csv", index=False
        )
        pd.DataFrame(columns=empty_cols).to_csv(
            output_dir / "time_summary_interactive.csv", index=False
        )
        dense_cols = ["model", "strategy", "seed", "n_datasets"] + [f"iter_{i}" for i in range(6)]
        pd.DataFrame(columns=dense_cols + ["auc"]).to_csv(
            output_dir / "dice_summary_interactive_dense.csv", index=False
        )
        pd.DataFrame(columns=dense_cols).to_csv(
            output_dir / "time_summary_interactive_dense.csv", index=False
        )
    else:
        logger.info("-- Process Interactive Prompt Results --")
        pivot_df_inter_dice = _interactive_wide_summary(df_summary_inter, "mean_dice", with_auc=True)
        logger.info("-- Save Interactive Prompt Dice Summary (per dataset) --")
        pivot_df_inter_dice.to_csv(output_dir / "dice_summary_interactive.csv", index=False)

        pivot_df_inter_time = _interactive_wide_summary(df_summary_inter, "mean_time")
        logger.info("-- Save Interactive Prompt Time Summary (per dataset) --")
        pivot_df_inter_time.to_csv(output_dir / "time_summary_interactive.csv", index=False)

        pivot_df_inter_dice_dense = _interactive_model_summary(
            df_summary_inter, "mean_dice", with_auc=True
        )
        logger.info("-- Save Interactive Prompt Dice Summary (dense) --")
        pivot_df_inter_dice_dense.to_csv(
            output_dir / "dice_summary_interactive_dense.csv", index=False
        )

        pivot_df_inter_time_dense = _interactive_model_summary(df_summary_inter, "mean_time")
        logger.info("-- Save Interactive Prompt Time Summary (dense) --")
        pivot_df_inter_time_dense.to_csv(
            output_dir / "time_summary_interactive_dense.csv", index=False
        )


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
