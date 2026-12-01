"""Loading and shaping the data behind the figures.

Two kinds of function live here: ``build_*`` functions that produce the long
table a figure draws from, and ``*_dense`` functions that reshape it into the
wide CSV exported alongside the figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Collection

import numpy as np
import pandas as pd

from config import (
    BOX_3D_MODELS, BOX_3D_STRATEGY, INPUT_DIR,
    BOX_CURVES, ITERATION_TYPES_INPUT, ITER_COLS, MODEL_DISPLAY, POINT_CURVES,
    POINT_SAMPLING_FN_ONLY_MODELS, POINT_SAMPLING_SCHEMES, POINT_STRATEGIES_BY_MODEL,
    PROMPTING_STYLE_MAIN_RESULT_OVERRIDES,
    PROMPTING_STYLE_STRATEGIES, PROMPTING_STYLE_SUBPLOT_B_OVERRIDES,
    RANDOM_PROMPT_LABEL, RANDOM_PROMPT_INTERACTION_INDEX, RANDOM_PROMPT_MODEL,
    RANDOM_PROMPT_STRATEGY, SINGLE_SLICE_BOX_MODELS,
    SINGLE_SLICE_BOX_STRATEGIES_BY_MODEL, THREE_D_POINT_MODELS, TIME_STRATEGY_OVERRIDES,
    TWO_D_BOX_MODELS, TWO_D_INTERACTION_X, TWO_D_MODELS, TWO_D_ONE_BOX_STRATEGIES,
    TWO_D_POINT_MODELS, TWO_D_POINT_STRATEGY, point_sampling_strategy, read_csv,
)

# The dense time summary has been written under both names.
TIME_SUMMARY_CANDIDATES = ['time_summary_interactive_dense.csv', 'time_summars_interactive_dense.csv']

STATIC_PANEL_LETTERS = {"Static point": "a", "Static box": "b"}
CURVE_PANEL_LETTERS = {"point_interactive": "c", "prompting_style_comparison": "d"}
# The x-axis groups of the quantitative figure's panels a and b.
STATIC_GROUPS = {
    "Static point": [(TWO_D_MODELS, "Point per slice"), (THREE_D_POINT_MODELS, "Point")],
    "Static box": [
        (TWO_D_BOX_MODELS, "2D box per slice"),
        (SINGLE_SLICE_BOX_MODELS, "2D box"),
        (BOX_3D_MODELS, "3D box"),
    ],
}


def _interactive_records(
    df: pd.DataFrame,
    *,
    models: list[str],
    strategies_by_model: dict[str, str],
    subplot: str,
    group: str,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for model in models:
        strategy = strategies_by_model[model]
        rows = df[(df["model"] == model) & (df["strategy"] == strategy)]
        for _, row in rows.iterrows():
            dice = pd.to_numeric(row["iter_0"], errors="coerce")
            if pd.isna(dice):
                continue
            records.append(
                {
                    "subplot": subplot,
                    "group": group,
                    "model": model,
                    "display_name": MODEL_DISPLAY[model],
                    "dataset": row["dataset"],
                    "n_cases": row["n_cases"],
                    "strategy": strategy,
                    "dice": float(dice),
                    "dice_percent": float(dice) * 100,
                    "source": "dice_summary_interactive.csv:iter_0",
                }
            )
    return records

def _static_dataset_records(
    df: pd.DataFrame,
    *,
    models: list[str],
    strategy: str,
    subplot: str,
    group: str,
) -> list[dict[str, object]]:
    dataset_cols = [col for col in df.columns if col.startswith("Dataset")]
    records: list[dict[str, object]] = []
    for model in models:
        rows = df[(df["model"] == model) & (df["strategy"] == strategy)]
        for _, row in rows.iterrows():
            for dataset in dataset_cols:
                dice = pd.to_numeric(row[dataset], errors="coerce")
                if pd.isna(dice):
                    continue
                records.append(
                    {
                        "subplot": subplot,
                        "group": group,
                        "model": model,
                        "display_name": MODEL_DISPLAY[model],
                        "dataset": dataset,
                        "n_cases": np.nan,
                        "strategy": strategy,
                        "dice": float(dice),
                        "dice_percent": float(dice) * 100,
                        "source": "dice_summary.csv:dataset_columns",
                    }
                )
    return records

def build_static_distribution_table(input_dir: Path) -> pd.DataFrame:
    interactive_df = read_csv(input_dir / "dice_summary_interactive.csv")
    static_df = read_csv(input_dir / "dice_summary.csv")

    interactive_required_cols = {"model", "dataset", "strategy", "n_cases", "iter_0"}
    missing_cols = interactive_required_cols.difference(interactive_df.columns)
    if missing_cols:
        missing = ", ".join(sorted(missing_cols))
        raise ValueError(f"dice_summary_interactive.csv is missing required column(s): {missing}")

    static_required_cols = {"model", "strategy"}
    missing_cols = static_required_cols.difference(static_df.columns)
    if missing_cols:
        missing = ", ".join(sorted(missing_cols))
        raise ValueError(f"dice_summary.csv is missing required column(s): {missing}")

    records = []
    records.extend(
        _interactive_records(
            interactive_df,
            models=THREE_D_POINT_MODELS,
            strategies_by_model=POINT_STRATEGIES_BY_MODEL,
            subplot="Static point",
            group="3D Point",
        )
    )
    for model in SINGLE_SLICE_BOX_MODELS:
        records.extend(
            _static_dataset_records(
                static_df,
                models=[model],
                strategy=SINGLE_SLICE_BOX_STRATEGIES_BY_MODEL[model],
                subplot="Static box",
                group="2D Box",
            )
        )
    records.extend(
        _static_dataset_records(
            static_df,
            models=BOX_3D_MODELS,
            strategy=BOX_3D_STRATEGY,
            subplot="Static box",
            group="3D Box",
        )
    )
    return pd.DataFrame.from_records(records)


def build_curve_table(input_dir: Path) -> pd.DataFrame:
    df = read_csv(input_dir / "dice_summary_interactive_dense.csv")
    required_cols = {"model", "strategy", *ITER_COLS}
    missing_cols = required_cols.difference(df.columns)
    if missing_cols:
        missing = ", ".join(sorted(missing_cols))
        raise ValueError(
            f"dice_summary_interactive_dense.csv is missing required column(s): {missing}"
        )

    records = []
    for model, strategy, prompt_type in POINT_CURVES + BOX_CURVES:
        rows = df[(df["model"] == model) & (df["strategy"] == strategy)]
        for _, row in rows.iterrows():
            for iteration, col in enumerate(ITER_COLS):
                dice = pd.to_numeric(row[col], errors="coerce")
                if pd.isna(dice):
                    continue
                records.append(
                    {
                        "model": model,
                        "display_name": MODEL_DISPLAY[model],
                        "strategy": strategy,
                        "prompt_type": prompt_type,
                        "iteration": iteration,
                        "dice": float(dice),
                        "dice_percent": float(dice) * 100,
                        "source": f"dice_summary_interactive_dense.csv:{col}",
                    }
                )
    return pd.DataFrame.from_records(records)


def build_static_and_curve_table(input_dir: Path) -> pd.DataFrame:
    static_table = build_static_distribution_table(input_dir).copy()
    static_table.insert(0, "figure_row", "static_distribution")
    curve_table = build_curve_table(input_dir).copy()
    curve_table.insert(0, "figure_row", "interactive_curve")
    return pd.concat([static_table, curve_table], ignore_index=True, sort=False)

def _read_time_summary(input_dir: Path) -> tuple[pd.DataFrame, str]:
    for filename in TIME_SUMMARY_CANDIDATES:
        path = input_dir / filename
        if path.exists():
            return read_csv(path), filename
    expected = " or ".join(TIME_SUMMARY_CANDIDATES)
    raise FileNotFoundError(f"Required input file not found: {input_dir} / {expected}")


def build_3d_time_table(input_dir: Path) -> pd.DataFrame:
    dice_df = read_csv(input_dir / "dice_summary_interactive_dense.csv")
    time_df, time_source = _read_time_summary(input_dir)

    required_cols = {"model", "strategy", *ITER_COLS}
    for source_name, df in [
        ("dice_summary_interactive_dense.csv", dice_df),
        (time_source, time_df),
    ]:
        missing_cols = required_cols.difference(df.columns)
        if missing_cols:
            missing = ", ".join(sorted(missing_cols))
            raise ValueError(f"{source_name} is missing required column(s): {missing}")

    records = []
    for model, strategy, prompt_type in POINT_CURVES + BOX_CURVES:
        dice_rows = dice_df[(dice_df["model"] == model) & (dice_df["strategy"] == strategy)]
        time_strategy = TIME_STRATEGY_OVERRIDES.get((model, strategy), strategy)
        time_rows = time_df[(time_df["model"] == model) & (time_df["strategy"] == time_strategy)]
        row_count = min(len(dice_rows), len(time_rows))
        if row_count == 0:
            continue

        for row_index in range(row_count):
            dice_row = dice_rows.iloc[row_index]
            time_row = time_rows.iloc[row_index]
            cumulative_time = 0.0
            for iteration, col in enumerate(ITER_COLS):
                dice = pd.to_numeric(dice_row[col], errors="coerce")
                interaction_time = pd.to_numeric(time_row[col], errors="coerce")
                if pd.isna(dice) or pd.isna(interaction_time):
                    continue

                cumulative_time += float(interaction_time)
                records.append(
                    {
                        "model": model,
                        "display_name": MODEL_DISPLAY[model],
                        "strategy": strategy,
                        "prompt_type": prompt_type,
                        "iteration": iteration,
                        "time_seconds": float(interaction_time),
                        "cumulative_time_seconds": cumulative_time,
                        "dice": float(dice),
                        "dice_percent": float(dice) * 100,
                        "dice_source": f"dice_summary_interactive_dense.csv:{col}",
                        "time_source": f"{time_source}:{time_strategy}:{col}",
                    }
                )

    return pd.DataFrame.from_records(records)

def _build_prompting_style_record(
    *,
    type_index: int,
    interaction_type: str,
    interaction_label: str,
    iteration: int,
    dice: float,
    source: str,
) -> dict[str, object]:
    return {
        "figure_row": "prompting_style_comparison",
        "legend_iteration": iteration,
        "source_iteration": iteration,
        "interaction_type": interaction_type,
        "interaction_label": interaction_label,
        "interaction_index": type_index,
        "iteration": iteration,
        "dice": dice,
        "dice_percent": dice * 100,
        "source": source,
    }

def build_prompting_style_table(
    input_path: Path = ITERATION_TYPES_INPUT,
    subplot_b_table: pd.DataFrame | None = None,
    main_results_dense_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Required input file not found: {input_path}")

    df = read_csv(input_path)
    iter_cols = [f"iter_{i}" for i in range(11)]
    required_cols = {"model", "strategy", *iter_cols}
    missing_cols = required_cols.difference(df.columns)
    if missing_cols:
        missing = ", ".join(sorted(missing_cols))
        raise ValueError(f"{input_path.name} is missing required column(s): {missing}")

    use_subplot_b_overrides = subplot_b_table is not None
    use_main_result_overrides = main_results_dense_table is not None
    available_strategies = set(df.loc[df["model"] == "nninteractive", "strategy"])
    missing_strategies = [
        strategy
        for strategy, interaction_label in PROMPTING_STYLE_STRATEGIES
        if not (
            use_subplot_b_overrides
            and interaction_label in PROMPTING_STYLE_SUBPLOT_B_OVERRIDES
        )
        if not (
            use_main_result_overrides
            and interaction_label in PROMPTING_STYLE_MAIN_RESULT_OVERRIDES
        )
        if strategy not in available_strategies
        if interaction_label != "2D box + point"  # FINAL 30 Nov: dropped from Fig. 3d, not exported
    ]
    if missing_strategies:
        missing = ", ".join(missing_strategies)
        raise ValueError(f"{input_path.name} is missing required strategy row(s): {missing}")

    if main_results_dense_table is not None:
        main_missing_cols = {"model", "strategy", *iter_cols}.difference(
            main_results_dense_table.columns
        )
        if main_missing_cols:
            missing = ", ".join(sorted(main_missing_cols))
            raise ValueError(
                f"main results dice_summary_interactive_dense.csv is missing required column(s): {missing}"
            )

    records = []
    for type_index, (strategy, interaction_label) in enumerate(PROMPTING_STYLE_STRATEGIES):
        if interaction_label == "2D box + point":  # FINAL 30 Nov: dropped from Fig. 3d, not exported
            continue
        if (
            main_results_dense_table is not None
            and interaction_label in PROMPTING_STYLE_MAIN_RESULT_OVERRIDES
        ):
            main_strategy = PROMPTING_STYLE_MAIN_RESULT_OVERRIDES[interaction_label]
            rows = main_results_dense_table[
                (main_results_dense_table["model"] == "nninteractive")
                & (main_results_dense_table["strategy"] == main_strategy)
            ]
            if rows.empty:
                raise ValueError(
                    "main results dice_summary_interactive_dense.csv is missing "
                    f"nnInteractive strategy row: {main_strategy}"
                )
            row = rows.iloc[0]
            for iteration, col in enumerate(iter_cols):
                dice = pd.to_numeric(row[col], errors="coerce")
                if pd.isna(dice):
                    continue
                records.append(
                    _build_prompting_style_record(
                        type_index=type_index,
                        interaction_type=main_strategy,
                        interaction_label=interaction_label,
                        iteration=iteration,
                        dice=float(dice),
                        source=f"dice_summary_interactive_dense.csv:{col}",
                    )
                )
            continue

        if (
            subplot_b_table is not None
            and interaction_label in PROMPTING_STYLE_SUBPLOT_B_OVERRIDES
        ):
            prompt_type = PROMPTING_STYLE_SUBPLOT_B_OVERRIDES[interaction_label]
            rows = subplot_b_table[
                (subplot_b_table["figure_row"] == "interactive_curve")
                & (subplot_b_table["model"] == "nninteractive")
                & (subplot_b_table["prompt_type"] == prompt_type)
            ].sort_values("iteration")
            if rows.empty:
                raise ValueError(
                    f"subplot B table is missing nnInteractive {prompt_type} row(s)"
                )
            for _, row in rows.iterrows():
                dice = pd.to_numeric(row["dice"], errors="coerce")
                if pd.isna(dice):
                    continue
                records.append(
                    _build_prompting_style_record(
                        type_index=type_index,
                        # The strategy the curve was actually taken from, not the
                        # configured one it stands in for - the export labels the
                        # row with this, and n_datasets and auc are looked up by it.
                        interaction_type=row["strategy"],
                        interaction_label=interaction_label,
                        iteration=int(row["iteration"]),
                        dice=float(dice),
                        source=f"subplot B nnInteractive {prompt_type}:{row['source']}",
                    )
                )
            continue

        rows = df[(df["model"] == "nninteractive") & (df["strategy"] == strategy)]
        row = rows.iloc[0]
        for iteration, col in enumerate(iter_cols):
            dice = pd.to_numeric(row[col], errors="coerce")
            if pd.isna(dice):
                continue
            records.append(
                _build_prompting_style_record(
                    type_index=type_index,
                    interaction_type=strategy,
                    interaction_label=interaction_label,
                    iteration=iteration,
                    dice=float(dice),
                    source=f"{input_path}:{col}",
                )
            )
    return pd.DataFrame.from_records(records)

def _one_box_records(df: pd.DataFrame) -> list[dict[str, object]]:
    dataset_cols = [col for col in df.columns if col.startswith("Dataset")]
    records: list[dict[str, object]] = []
    for model in TWO_D_BOX_MODELS:
        strategy = TWO_D_ONE_BOX_STRATEGIES[model]
        rows = df[(df["model"] == model) & (df["strategy"] == strategy)]
        for _, row in rows.iterrows():
            for dataset in dataset_cols:
                dice = pd.to_numeric(row[dataset], errors="coerce")
                if pd.isna(dice):
                    continue
                records.append(
                    {
                        "panel": "static_box",
                        "model": model,
                        "display_name": MODEL_DISPLAY[model],
                        "dataset": dataset,
                        "strategy": strategy,
                        "dice": float(dice),
                        "dice_percent": float(dice) * 100,
                        "source": "dice_summary.csv:dataset_columns",
                    }
                )
    return records

def _build_static_table(input_dir: Path) -> pd.DataFrame:
    interactive_df = read_csv(input_dir / "dice_summary_interactive.csv")
    static_df = read_csv(input_dir / "dice_summary.csv")
    # The interpolation runs are collected into the same dice_summary.csv.
    interpolation_df = static_df
    required_interactive = {"model", "dataset", "strategy", "n_cases", "iter_0"}
    if missing := required_interactive.difference(interactive_df.columns):
        raise ValueError(f"dice_summary_interactive.csv is missing required column(s): {', '.join(sorted(missing))}")
    if missing := {"model", "strategy"}.difference(static_df.columns):
        raise ValueError(f"dice_summary.csv is missing required column(s): {', '.join(sorted(missing))}")

    records = []
    records.extend(
        _interactive_records(
            interactive_df,
            models=THREE_D_POINT_MODELS,
            strategies_by_model=POINT_STRATEGIES_BY_MODEL,
            subplot="Static point",
            group="3D models",
        )
    )
    records.extend(
        _interactive_records(
            interactive_df,
            models=TWO_D_MODELS,
            strategies_by_model={model: TWO_D_POINT_STRATEGY for model in TWO_D_MODELS},
            subplot="Static point",
            group="2D models",
        )
    )
    records.extend(_one_box_records(interpolation_df))
    for model in SINGLE_SLICE_BOX_MODELS:
        records.extend(
            _static_dataset_records(
                static_df,
                models=[model],
                strategy=SINGLE_SLICE_BOX_STRATEGIES_BY_MODEL[model],
                subplot="Static box",
                group="2D box",
            )
        )
    records.extend(
        _static_dataset_records(
            static_df,
            models=BOX_3D_MODELS,
            strategy=BOX_3D_STRATEGY,
            subplot="Static box",
            group="3D models",
        )
    )
    table = pd.DataFrame.from_records(records)
    return table.replace({"panel": {"static_box": "Static box"}})

def _build_point_curve_table(input_dir: Path) -> pd.DataFrame:
    df = read_csv(input_dir / "dice_summary_interactive_dense.csv")
    required_cols = {"model", "strategy", *ITER_COLS}
    if missing := required_cols.difference(df.columns):
        raise ValueError(f"dice_summary_interactive_dense.csv is missing required column(s): {', '.join(sorted(missing))}")

    records = []
    point_curves = POINT_CURVES + [
        (model, TWO_D_POINT_STRATEGY, "Point") for model in TWO_D_MODELS
    ]
    for model, strategy, prompt_type in point_curves:
        rows = df[(df["model"] == model) & (df["strategy"] == strategy)]
        for _, row in rows.iterrows():
            for iteration, col in enumerate(ITER_COLS):
                dice = pd.to_numeric(row[col], errors="coerce")
                if pd.isna(dice):
                    continue
                records.append(
                    {
                        "panel": "point_interactive",
                        "model": model,
                        "display_name": MODEL_DISPLAY[model],
                        "model_group": "2D models" if model in TWO_D_MODELS else "3D models",
                        "strategy": strategy,
                        "prompt_type": prompt_type,
                        "iteration": iteration,
                        "dice": float(dice),
                        "dice_percent": float(dice) * 100,
                        "source": f"dice_summary_interactive_dense.csv:{col}",
                    }
                )
    return pd.DataFrame.from_records(records)

def _build_random_prompt_table(input_path: Path = ITERATION_TYPES_INPUT) -> pd.DataFrame:
    df = read_csv(input_path)
    if missing := {"model", "strategy", *ITER_COLS}.difference(df.columns):
        raise ValueError(f"{input_path} is missing required column(s): {', '.join(sorted(missing))}")

    rows = df[(df["model"] == RANDOM_PROMPT_MODEL) & (df["strategy"] == RANDOM_PROMPT_STRATEGY)]
    if rows.empty:
        raise ValueError(
            f"{input_path} is missing {RANDOM_PROMPT_MODEL} strategy row: {RANDOM_PROMPT_STRATEGY}"
        )

    row = rows.iloc[0]
    records = []
    for iteration, col in enumerate(ITER_COLS):
        dice = pd.to_numeric(row[col], errors="coerce")
        if pd.isna(dice):
            continue
        records.append(
            {
                "panel": "prompting_style_comparison",
                "figure_row": "prompting_style_comparison",
                "legend_iteration": iteration,
                "source_iteration": iteration,
                "interaction_type": RANDOM_PROMPT_STRATEGY,
                "interaction_label": RANDOM_PROMPT_LABEL,
                "interaction_index": RANDOM_PROMPT_INTERACTION_INDEX,
                "iteration": iteration,
                "dice": float(dice),
                "dice_percent": float(dice) * 100,
                "source": f"{input_path}:{col}",
            }
        )
    return pd.DataFrame.from_records(records)

def build_table(input_dir: Path, iteration_types_input: Path = ITERATION_TYPES_INPUT) -> pd.DataFrame:
    """Figure 3's table. ``iteration_types_input``: the dense summary of nnInteractive's
    interaction-type runs (panel d)."""
    static_table = _build_static_table(input_dir)
    point_table = _build_point_curve_table(input_dir)
    main_dense = read_csv(input_dir / "dice_summary_interactive_dense.csv")
    figure4_table = build_static_and_curve_table(input_dir)
    side_table = build_prompting_style_table(
        input_path=iteration_types_input,
        subplot_b_table=figure4_table,
        main_results_dense_table=main_dense,
    )
    side_table = side_table[side_table["interaction_label"] != "2D box + point"].copy()
    side_table["interaction_index"] = side_table["interaction_label"].map(
        {"2D box": 4, "Point": 5, "Scribble": 0}
    ).fillna(side_table["interaction_index"])
    side_table["panel"] = "prompting_style_comparison"
    random_table = _build_random_prompt_table(iteration_types_input)
    return pd.concat(
        [static_table, point_table, side_table, random_table], ignore_index=True, sort=False
    )

def _pool_interactive(per_dataset: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset interactive Dice rows -> one row per run, as ``collect_results``
    pools them: mean over the datasets per step, AUC = mean over the steps."""
    keys = ["model", "strategy", "seed"]
    grouped = per_dataset.groupby(keys, as_index=False)
    dense = grouped[ITER_COLS].mean().merge(
        grouped["dataset"].nunique().rename(columns={"dataset": "n_datasets"}), on=keys
    )
    dense["auc"] = dense[ITER_COLS].mean(axis=1, skipna=False)
    return dense[[*keys, "n_datasets", *ITER_COLS, "auc"]].round(4)


def write_dataset_subset(
    input_dir: Path, iteration_types_input: Path, dataset_ids: list[int], output_dir: Path
) -> tuple[Path, Path]:
    """The Dice summaries a figure reads, restricted to ``dataset_ids``.

    Writes ``dice_summary.csv``, ``dice_summary_interactive.csv`` and
    ``dice_summary_interactive_dense.csv`` for the main results into ``output_dir`` and
    the dense interaction-type summary beside them; returns (main results folder,
    interaction-type dense file), the two inputs of ``build_table``.

    The pooled values are recomputed from the per-dataset summaries, which are
    rounded to four decimals, so they can differ from a pooling of the raw results
    by up to 0.01 Dice points.
    """
    datasets = [f"Dataset{dataset_id:03d}" for dataset_id in dataset_ids]
    output_dir.mkdir(parents=True, exist_ok=True)

    static = read_csv(input_dir / "dice_summary.csv")
    if missing := [d for d in datasets if d not in static.columns]:
        raise ValueError(f"dice_summary.csv has no column for {missing}")
    static = static[[c for c in static.columns if not c.startswith("Dataset") and c != "mean"] + datasets]
    static["mean"] = static[datasets].mean(axis=1, skipna=False).round(4)
    static.to_csv(output_dir / "dice_summary.csv", index=False)

    def subset(source: Path, per_dataset_name: str, dense_name: str) -> Path:
        per_dataset = read_csv(source)
        per_dataset = per_dataset[per_dataset["dataset"].isin(datasets)]
        per_dataset.to_csv(output_dir / per_dataset_name, index=False)
        _pool_interactive(per_dataset).to_csv(output_dir / dense_name, index=False)
        return output_dir / dense_name

    subset(
        input_dir / "dice_summary_interactive.csv",
        "dice_summary_interactive.csv", "dice_summary_interactive_dense.csv",
    )
    iteration_types_dense = subset(
        iteration_types_input.with_name("dice_summary_interactive.csv"),
        "iteration_types_dice_summary_interactive.csv",
        "iteration_types_dice_summary_interactive_dense.csv",
    )
    return output_dir, iteration_types_dense


def _build_2d_time_table(input_dir: Path) -> pd.DataFrame:
    dice_df = read_csv(input_dir / "dice_summary_interactive_dense.csv")
    time_df = read_csv(input_dir / "time_summary_interactive_dense.csv")
    required = {"model", "strategy", *ITER_COLS}
    for source, df in [("dice_summary_interactive_dense.csv", dice_df), ("time_summary_interactive_dense.csv", time_df)]:
        if missing := required.difference(df.columns):
            raise ValueError(f"{source} is missing required column(s): {', '.join(sorted(missing))}")

    records = []
    for model in TWO_D_POINT_MODELS:
        dice_rows = dice_df[(dice_df["model"] == model) & (dice_df["strategy"] == TWO_D_POINT_STRATEGY)]
        time_rows = time_df[(time_df["model"] == model) & (time_df["strategy"] == TWO_D_POINT_STRATEGY)]
        if dice_rows.empty or time_rows.empty:
            continue
        cumulative_time = 0.0
        dice_row, time_row = dice_rows.iloc[0], time_rows.iloc[0]
        for iteration, col in enumerate(ITER_COLS):
            dice = pd.to_numeric(dice_row[col], errors="coerce")
            interaction_time = pd.to_numeric(time_row[col], errors="coerce")
            if pd.isna(dice) or pd.isna(interaction_time):
                continue
            cumulative_time += float(interaction_time)
            records.append(
                {
                    "model": model,
                    "display_name": MODEL_DISPLAY[model],
                    "model_group": "2D models",
                    "strategy": TWO_D_POINT_STRATEGY,
                    "prompt_type": "Point",
                    "iteration": iteration,
                    "cumulative_time_seconds": cumulative_time,
                    "dice": float(dice),
                    "dice_percent": float(dice) * 100,
                    "dice_source": f"dice_summary_interactive_dense.csv:{col}",
                    "time_source": f"time_summary_interactive_dense.csv:{col}",
                }
            )
    return pd.DataFrame.from_records(records)

def build_time_table(input_dir: Path) -> pd.DataFrame:
    table = build_3d_time_table(input_dir)
    table = table[table["prompt_type"] == "Point"].copy()
    return pd.concat([table, _build_2d_time_table(input_dir)], ignore_index=True, sort=False)

def static_dense_table(table: pd.DataFrame) -> pd.DataFrame:
    """Panels a and b: one row per model, one column per dataset, plus mean/median."""
    rows = table[table["dataset"].notna()].copy()
    rows["panel_name"] = rows["subplot"].fillna(rows["panel"])
    rows = rows[rows["panel_name"].isin(STATIC_PANEL_LETTERS)]
    rows["panel"] = rows["panel_name"].map(STATIC_PANEL_LETTERS)

    def group_of(row) -> str:
        for models, label in STATIC_GROUPS[row["panel_name"]]:
            if row["model"] in models:
                return label
        return ""

    rows["group"] = rows.apply(group_of, axis=1)

    index = ["panel", "panel_name", "group", "model", "display_name", "strategy"]
    wide = (
        rows.pivot_table(index=index, columns="dataset", values="dice_percent", aggfunc="mean")
        .reset_index()
        .rename_axis(columns=None)
    )
    dataset_cols = sorted(c for c in wide.columns if str(c).startswith("Dataset"))
    # How many datasets actually contributed, so a short row is visible as such.
    wide.insert(6, "n_datasets", wide[dataset_cols].notna().sum(axis=1))
    wide["mean"] = wide[dataset_cols].mean(axis=1)
    wide["median"] = wide[dataset_cols].median(axis=1)
    return wide.sort_values(["panel", "group", "display_name"]).round(4)

def curve_dense_table(
    table: pd.DataFrame, n_datasets: dict | None = None, auc: dict | None = None
) -> pd.DataFrame:
    """Panels c and d: one row per curve, one column per refinement step."""
    rows = table[table["panel"].isin(CURVE_PANEL_LETTERS)].copy()
    rows["panel_name"] = rows["panel"]
    rows["panel"] = rows["panel_name"].map(CURVE_PANEL_LETTERS)
    rows["model"] = rows["model"].fillna("nninteractive")
    rows["display_name"] = rows["display_name"].fillna(rows["interaction_label"])
    rows["strategy"] = rows["strategy"].fillna(rows["interaction_type"])
    rows["group"] = rows["model_group"].fillna("interaction type")

    index = ["panel", "panel_name", "group", "model", "display_name", "strategy"]
    wide = (
        rows.pivot_table(index=index, columns="iteration", values="dice_percent", aggfunc="mean")
        .reset_index()
        .rename_axis(columns=None)
    )
    wide = wide.rename(columns={c: f"iter_{int(c)}" for c in wide.columns if isinstance(c, float)})
    lookup = n_datasets or {}
    wide.insert(
        6, "n_datasets",
        [lookup.get((m, s)) for m, s in zip(wide["model"], wide["strategy"])],
    )
    wide = _append_auc(wide, auc)
    return wide.sort_values(["panel", "group", "display_name"]).round(4)

def dense_n_datasets(
    input_dir: Path, iteration_types_input: Path = ITERATION_TYPES_INPUT
) -> dict[tuple[str, str], int]:
    """(model, strategy) -> n_datasets, from every dense summary a figure reads."""
    # The main results last: a curve in both files (nnInteractive's point curve) takes
    # the main run's value, the run panels c and d draw.
    sources = [
        iteration_types_input,
        input_dir / "dice_summary_interactive_dense.csv",
    ]
    lookup: dict[tuple[str, str], int] = {}
    for source in sources:
        if not source.exists():
            continue
        frame = read_csv(source)
        if not {"model", "strategy", "n_datasets"}.issubset(frame.columns):
            continue
        for row in frame.itertuples():
            lookup[(row.model, row.strategy)] = int(row.n_datasets)
    return lookup

def dense_auc(
    input_dir: Path, iteration_types_input: Path = ITERATION_TYPES_INPUT
) -> dict[tuple[str, str], float]:
    """(model, strategy) -> refinement AUC in Dice %, from the dense summaries.

    The AUC is read, never recomputed: ``_add_auc`` in ``collect_results`` (and
    ``import_iteration_types``, which calls it) is the one definition, and the
    figure exports carry exactly the number it produced. Scaled by 100 only to
    match the Dice % of the exported curve columns.
    """
    # The main results last: a curve in both files (nnInteractive's point curve) takes
    # the main run's value, the run panels c and d draw.
    sources = [
        iteration_types_input,
        input_dir / "dice_summary_interactive_dense.csv",
    ]
    lookup: dict[tuple[str, str], float] = {}
    for source in sources:
        frame = read_csv(source)
        if "auc" not in frame.columns:
            raise ValueError(
                f"{source.name} has no auc column - re-run collect_results (or, for the "
                "iteration-types file, import_iteration_types --overwrite)."
            )
        for row in frame.itertuples():
            lookup[(row.model, row.strategy)] = float(row.auc) * 100.0
    return lookup


def _append_auc(wide: pd.DataFrame, auc: dict | None) -> pd.DataFrame:
    """Add the ``auc`` column, refusing to export a curve without one.

    These CSVs are the source the paper's numbers are quoted from, so a missing
    AUC is an error rather than a blank cell.
    """
    if auc is None:
        return wide
    values = [auc.get((m, s)) for m, s in zip(wide["model"], wide["strategy"])]
    missing = sorted({(m, s) for (m, s), v in zip(zip(wide["model"], wide["strategy"]), values) if v is None})
    if missing:
        raise ValueError(f"no AUC for {len(missing)} exported curve(s): {missing}")
    return wide.assign(auc=values)


def build_interaction_table(input_dir: Path) -> pd.DataFrame:
    """Figure 1 panel c's curves, re-expressed against human interactions.

    A 3D method places one prompt per refinement step; a 2D method places one per
    slice, so each of its steps costs TWO_D_INTERACTION_X interactions. Step 0 is
    the initial prompt, hence the +1.
    """
    table = _build_point_curve_table(input_dir).copy()
    per_step = table["model"].isin(TWO_D_POINT_MODELS).map(
        {True: TWO_D_INTERACTION_X, False: 1.0}
    )
    table["n_interactions"] = (table["iteration"] + 1) * per_step
    return table

def curve_x_dense(
    table: pd.DataFrame,
    panel: str,
    panel_name: str,
    x_column: str,
    x_name: str,
    n_datasets: dict | None = None,
    auc: dict | None = None,
) -> pd.DataFrame:
    """One row per curve, in the same shape as the figure 1 exports.

    Each panel plots Dice against a per-step x value, so a row carries both
    series: ``<x_name>_0..10`` beside ``dice_0..10``.
    """
    rows = table.copy()
    rows["panel"] = panel
    rows["panel_name"] = panel_name
    # Derive the group from the model lists: the 3D time table carries no
    # model_group column of its own.
    rows["group"] = [
        "2D models" if model in TWO_D_POINT_MODELS else "3D models"
        for model in rows["model"]
    ]

    index = ["panel", "panel_name", "group", "model", "display_name", "strategy"]
    frames = []
    for values, prefix in [(x_column, x_name), ("dice_percent", "dice")]:
        frames.append(
            rows.pivot_table(index=index, columns="iteration", values=values, aggfunc="mean")
            .rename(columns=lambda i: f"{prefix}_{int(i)}")
            .rename_axis(columns=None)
        )
    wide = pd.concat(frames, axis=1).reset_index()

    lookup = n_datasets or {}
    wide.insert(
        6, "n_datasets",
        [lookup.get((m, st)) for m, st in zip(wide["model"], wide["strategy"])],
    )
    wide = _append_auc(wide, auc)
    return wide.sort_values(["group", "display_name"]).round(4)

def build_total_time_table(input_dir: Path) -> pd.DataFrame:
    """Per model and refinement step: inference seconds, interactions and Dice."""
    time = build_time_table(input_dir)[["model", "iteration", "cumulative_time_seconds"]]
    interactions = build_interaction_table(input_dir)[
        ["model", "display_name", "model_group", "strategy", "iteration",
         "n_interactions", "dice_percent"]
    ]
    return time.merge(interactions, on=["model", "iteration"]).sort_values(["model", "iteration"])

def with_total_time(table: pd.DataFrame, seconds_per_interaction: float) -> pd.DataFrame:
    return table.assign(
        total_time_s=table["cumulative_time_seconds"]
        + table["n_interactions"] * seconds_per_interaction
    )

def total_time_dense(
    table: pd.DataFrame,
    seconds_per_interaction: float,
    n_datasets: dict | None = None,
    auc: dict | None = None,
) -> pd.DataFrame:
    """Wide export in the same shape as the figure 1 and 2 tables."""
    rows = with_total_time(table, seconds_per_interaction)
    rows = rows.assign(
        seconds_per_interaction=seconds_per_interaction,
        group=[
            "2D models" if model in TWO_D_POINT_MODELS else "3D models"
            for model in rows["model"]
        ],
    )
    index = ["seconds_per_interaction", "group", "model", "display_name", "strategy"]
    frames = [
        rows.pivot_table(index=index, columns="iteration", values=values, aggfunc="mean")
        .rename(columns=lambda i: f"{prefix}_{int(i)}")
        .rename_axis(columns=None)
        for values, prefix in [("total_time_s", "total_s"), ("dice_percent", "dice")]
    ]
    wide = pd.concat(frames, axis=1).reset_index()
    lookup = n_datasets or {}
    wide.insert(
        5, "n_datasets",
        [lookup.get((m, s)) for m, s in zip(wide["model"], wide["strategy"])],
    )
    wide = _append_auc(wide, auc)
    return wide.sort_values(["seconds_per_interaction", "group", "display_name"]).round(4)


def build_point_sampling_table(
    input_dir: Path, both_error_modes: Collection[str] = ()
) -> pd.DataFrame:
    """Every 3D point model under each sampling scheme, one row per refinement step.

    A model in POINT_SAMPLING_FN_ONLY_MODELS is shown with its four
    false-negative-only runs, every other model with its four mixed-error runs;
    a model in ``both_error_modes`` gets both sets. ``main_text`` flags the
    curve the main text reports. A missing run raises: the figure must show the
    full comparison.
    """
    df = read_csv(input_dir / "dice_summary_interactive_dense.csv")
    records: list[dict[str, object]] = []
    for model in THREE_D_POINT_MODELS:
        if model in both_error_modes:
            modes = [False, True]
        else:
            modes = [model in POINT_SAMPLING_FN_ONLY_MODELS]
        for scheme, label in POINT_SAMPLING_SCHEMES:
            for fn_only in modes:
                strategy = point_sampling_strategy(scheme, fn_only)
                rows = df[(df["model"] == model) & (df["strategy"] == strategy)]
                if len(rows) != 1:
                    raise ValueError(f"expected one dense row for {model} / {strategy}, found {len(rows)}")
                row = rows.iloc[0]
                for iteration, column in enumerate(ITER_COLS):
                    records.append(
                        {
                            "model": model,
                            "display_name": MODEL_DISPLAY[model],
                            "scheme": scheme,
                            "scheme_label": label,
                            "fn_only": fn_only,
                            "main_text": strategy == POINT_STRATEGIES_BY_MODEL[model],
                            "strategy": strategy,
                            "iteration": iteration,
                            "dice_percent": float(row[column]) * 100,
                        }
                    )
    return pd.DataFrame(records)


def build_point_sampling_dataset_auc(input_dir: Path, table: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset refinement AUC (Dice %) of every curve in ``table``.

    Read from the ``auc`` column of the per-dataset summary, never recomputed, so
    ``_add_auc`` stays the one definition. Raises unless every curve has the
    same, complete set of datasets: the differences taken from this are paired.
    """
    df = read_csv(input_dir / "dice_summary_interactive.csv")
    if "auc" not in df.columns:
        raise ValueError("dice_summary_interactive.csv has no auc column - re-run collect_results.")
    curves = table[["model", "scheme", "scheme_label", "main_text", "strategy"]].drop_duplicates()
    rows = curves.merge(df[["model", "strategy", "dataset", "auc"]], on=["model", "strategy"])
    rows = rows.assign(auc=rows["auc"] * 100.0)
    datasets = rows.groupby(["model", "strategy"])["dataset"].apply(frozenset)
    if datasets.nunique() != 1 or len(datasets) != len(curves):
        raise ValueError("point sampling curves do not share one complete set of datasets")
    return rows


def point_sampling_dense(
    table: pd.DataFrame, n_datasets: dict | None = None, auc: dict | None = None
) -> pd.DataFrame:
    """One row per model and strategy, one column per refinement step."""
    index = ["model", "display_name", "scheme_label", "fn_only", "main_text", "strategy"]
    wide = (
        table.pivot_table(index=index, columns="iteration", values="dice_percent", aggfunc="mean")
        .rename(columns=lambda i: f"iter_{int(i)}")
        .rename_axis(columns=None)
        .reset_index()
    )
    lookup = n_datasets or {}
    wide.insert(
        6, "n_datasets",
        [lookup.get((m, st)) for m, st in zip(wide["model"], wide["strategy"])],
    )
    wide = _append_auc(wide, auc)
    order = {model: i for i, model in enumerate(THREE_D_POINT_MODELS)}
    return wide.sort_values(
        ["model", "scheme_label"], key=lambda c: c.map(order) if c.name == "model" else c
    ).round(4)


def timings_note(title: str, costs: list[str], inference: str) -> str:
    """Markdown note written beside an annotation-time figure: the time per human
    interaction it assumes, so the figure folder explains its own x axis.
    ``costs``: Markdown lines (bullets or a table) stating the assumed times;
    ``inference``: where the inference times come from."""
    return "\n".join([
        f"# Timings used in {title}",
        "",
        "The x axis, estimated total time per object (s), is",
        "",
        "    cumulative model inference time + time the human spends on the interactions",
        "",
        "as a mean over the benchmark objects (25 datasets, benchmark v3).",
        "",
        "## Time per human interaction (assumed, not measured)",
        "",
        *costs,
        "",
        "Step 0 is the run's initial prompt, every later step one correction; the times",
        "add up over the steps.",
        "",
        "A 3D model takes one prompt per step for the whole object. A 2D model needs the",
        f"prompt on every slice of the object, so each of its steps costs {TWO_D_INTERACTION_X:.2f} times",
        "as much (the mean number of annotated slices per object).",
        "",
        "## Inference time (measured)",
        "",
        inference,
        "",
        "The `_data.csv` in this folder holds the resulting values per model and step.",
        "",
    ])
