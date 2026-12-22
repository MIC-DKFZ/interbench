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
from natsort import natsorted

from interbench.io.saving import load_json

_DATASET_RE = re.compile(r"^Dataset\d+$")
_SEED_RE = re.compile(r"^seed\d+$")
_ITER_RE = re.compile(r"^iter[_-]?\d+$")
_RESULT_FILENAME = "results_summary.json"
_STEPS_RE = re.compile(r"__(\d+)steps$")
# Step columns written at least: iter_0 ... iter_10 (the initial prediction and ten corrections).
_MIN_LAST_STEP = 10


def _iter_dirs(path: Path):
    with os.scandir(path) as it:
        entries = [entry for entry in it if entry.is_dir()]
    return natsorted(entries, key=lambda e: e.name)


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
                            # e.g. iter1 or iter_01: stays out of the curves, whose steps are iter_0, iter_1, ...
                            if iter_entry.name != f"iter_{_iter_index(iter_entry.name)}":
                                logger.warning(f"Not counted as a step, expected iter_<k>: {iter_entry.path}")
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


def _iter_index(name: str) -> int:
    return int(re.sub(r"\D", "", name))


def _iter_cols(df_summary_inter: pd.DataFrame) -> list[str]:
    """``iter_0`` ... ``iter_K``: K is the last step in the data, at least 10."""
    last = _MIN_LAST_STEP
    if not df_summary_inter.empty:
        last = max(last, max(_iter_index(i) for i in df_summary_inter["iter"].unique()))
    return [f"iter_{i}" for i in range(last + 1)]


def _n_steps(strategy: str, df_summary_inter: pd.DataFrame) -> int:
    """Corrections of *strategy*: from its name (``..._10steps``), else the last step in the data."""
    m = _STEPS_RE.search(strategy)
    if m:
        return int(m.group(1))
    return max(_iter_index(i) for i in df_summary_inter.loc[df_summary_inter["strategy"] == strategy, "iter"].unique())


def _add_auc(wide: pd.DataFrame, df_summary_inter: pd.DataFrame) -> pd.DataFrame:
    """Area under the refinement curve: the mean Dice over the initial prediction and every correction of the
    strategy (iter_0 ... iter_n, n = its number of steps), all steps weighted equally.

    A curve missing any of these steps gets NaN rather than a mean over the steps that are there, so an incomplete
    run cannot pass for a finished one.
    """
    wide = wide.copy()
    wide["auc"] = np.nan
    for strategy, rows in wide.groupby("strategy").groups.items():
        cols = [f"iter_{i}" for i in range(_n_steps(strategy, df_summary_inter) + 1)]
        wide.loc[rows, "auc"] = wide.loc[rows, cols].mean(axis=1, skipna=False)
    return wide


def _interactive_wide_summary(
    df_summary_inter: pd.DataFrame, value_col: str, with_auc: bool = False
) -> pd.DataFrame:
    """Pivot interactive results into one row per dataset/strategy/seed with iter columns."""
    iter_cols = _iter_cols(df_summary_inter)
    base_cols = ["model", "dataset", "strategy", "seed", "n_cases"]
    extra_cols = ["auc"] if with_auc else []

    if df_summary_inter.empty:
        return pd.DataFrame(columns=base_cols + iter_cols + extra_cols)

    grouped = df_summary_inter.groupby(
        ["model", "dataset", "strategy", "seed", "n_cases", "iter"], as_index=False
    )[value_col].mean()

    # The groupby already made each key unique. Keep all-NaN curves for the completeness check.
    wide = grouped.pivot(index=base_cols, columns="iter", values=value_col).reset_index()

    wide.columns.name = None
    for col in iter_cols:
        if col not in wide.columns:
            wide[col] = np.nan

    wide = wide[base_cols + iter_cols]
    # Before rounding, so the AUC is taken from the unrounded curve.
    if with_auc:
        wide = _add_auc(wide, df_summary_inter)
    return wide.round(4)


def _interactive_model_summary(
    df_summary_inter: pd.DataFrame, value_col: str, with_auc: bool = False
) -> pd.DataFrame:
    """Aggregate interactive results across datasets for each model/strategy/seed/iteration.

    Each step is the mean over the datasets that have it. The AUC is NaN unless every dataset of the row has the
    complete curve, so it never mixes different sets of datasets between steps.
    """
    iter_cols = _iter_cols(df_summary_inter)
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

    # Keep the model row even when every dataset has undefined scores.
    wide = aggregated.pivot(index=base_cols, columns="iter", values=value_col).reset_index()
    wide.columns.name = None
    for col in iter_cols:
        if col not in wide.columns:
            wide[col] = np.nan

    wide = wide[base_cols + iter_cols]
    # The mean over steps commutes with the mean over datasets, so for complete
    # curves this equals the mean of the per-dataset AUCs.
    if with_auc:
        wide = _add_auc(wide, df_summary_inter)
        per_dataset_auc = _interactive_wide_summary(df_summary_inter, value_col, with_auc=True)
        incomplete = per_dataset_auc[per_dataset_auc["auc"].isna()][["model", "strategy", "seed"]].drop_duplicates()
        if not incomplete.empty:
            flag = wide.merge(incomplete.assign(_incomplete=True), on=["model", "strategy", "seed"], how="left")
            wide.loc[flag["_incomplete"].fillna(False).to_numpy(dtype=bool), "auc"] = np.nan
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
        # The folders are authoritative: results_summary.json keeps the names the folders had when it was
        # evaluated, which are stale after a folder is renamed.
        record_i["model"] = model
        record_i["dataset"] = dataset
        record_i["strategy"] = strategy
        if iter_name is not None:
            record_i["iter"] = iter_name
        else:
            record_i.pop("iter", None)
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
        empty_cols = ["model", "dataset", "strategy", "seed", "n_cases"] + _iter_cols(df_summary_inter)
        pd.DataFrame(columns=empty_cols + ["auc"]).to_csv(
            output_dir / "dice_summary_interactive.csv", index=False
        )
        pd.DataFrame(columns=empty_cols).to_csv(
            output_dir / "time_summary_interactive.csv", index=False
        )
        dense_cols = ["model", "strategy", "seed", "n_datasets"] + _iter_cols(df_summary_inter)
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
