"""Supplementary figure 3 - Point Sampling Strategies.

Every 3D point model ran four point sampling schemes: where the initial point is
placed, and which error a correction targets. One row per model and scheme
shows the scheme's refinement AUC minus that of the model's best scheme.

For each of the 18 datasets the difference is taken against the best scheme on
that same dataset; the mark is the mean of these paired differences and the
line its 95% t-interval. The best scheme is best on average, not on every
dataset, so an interval can reach above zero: one that crosses zero means the
scheme is not reliably worse than the best. The column on the right counts the
datasets on which each scheme is the best one.

The main-text scheme is the filled mark. SegVol is shown with its
false-negative-only runs (positive clicks only), every other model with mixed
errors, matching the curves the main text reports.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
from scipy.stats import t as student_t

import style
from config import (
    INPUT_DIR, MODEL_COLORS, MODEL_COLORS_HYBRID, MODEL_DISPLAY,
    POINT_SAMPLING_SCHEMES, THREE_D_POINT_MODELS, FigurePaths, model_palette,
    style_axis,
)
from panels import LEGEND_INK
from tables import (
    build_point_sampling_dataset_auc, build_point_sampling_table, dense_auc,
    dense_n_datasets, point_sampling_dense,
)

FILENAME_PREFIX = "FigureSup3 - Point Sampling Strategies"
EXPORT_SUBDIR = FILENAME_PREFIX

FIGURE_HEIGHT_MM = 125.0
FIGURE_HEIGHT_IN = FIGURE_HEIGHT_MM / style.MM_PER_INCH
CONFIDENCE = 0.95

# One header row per model, then one row per scheme.
ROWS_PER_MODEL = 1 + len(POINT_SAMPLING_SCHEMES)
N_ROWS = ROWS_PER_MODEL * len(THREE_D_POINT_MODELS)

# Marks at the 18-inch working size.
FOREST_MARKER_SIZE = 70
FOREST_MARKER_EDGEWIDTH = 1.6
FOREST_CI_LINEWIDTH = 2.4
ZERO_LINEWIDTH = 1.1
SECONDARY_INK = "#555555"

# Legend handles are drawn after the style pass, so at their final size.
LEGEND_MARKER_SIZE = 4.6
LEGEND_MARKER_EDGEWIDTH = 0.65
LEGEND_LINEWIDTH = 1.1


def scheme_row(model_index: int, scheme_index: int) -> int:
    return model_index * ROWS_PER_MODEL + 1 + scheme_index


def auc_stats(dataset_auc: pd.DataFrame) -> pd.DataFrame:
    """Per model and scheme: paired AUC difference to the best scheme, its
    t-interval across datasets, and the number of datasets it is best on."""
    records = []
    for model, rows in dataset_auc.groupby("model", sort=False):
        wide = rows.pivot(index="dataset", columns="scheme", values="auc")
        best = wide.mean().idxmax()
        winners = wide.idxmax(axis=1)
        for scheme in wide.columns:
            diff = wide[scheme] - wide[best]
            n = len(diff)
            half = student_t.ppf(0.5 + CONFIDENCE / 2, n - 1) * diff.std(ddof=1) / np.sqrt(n)
            records.append(
                {
                    "model": model,
                    "scheme": scheme,
                    "best_scheme": scheme == best,
                    "delta_auc": diff.mean(),
                    "ci_low": diff.mean() - half,
                    "ci_high": diff.mean() + half,
                    "datasets_best": int((winners == scheme).sum()),
                    "datasets_total": n,
                }
            )
    return pd.DataFrame(records)


def draw_auc_panel(ax: plt.Axes, stats: pd.DataFrame, main: dict) -> None:
    style_axis(ax)
    ax.grid(axis="y", visible=False)
    ax.axvline(0.0, color=SECONDARY_INK, linewidth=ZERO_LINEWIDTH, zorder=1)

    ticks, labels = [], []
    beside = blended_transform_factory(ax.transAxes, ax.transData)
    for m, model in enumerate(THREE_D_POINT_MODELS):
        color = MODEL_COLORS[model]
        ax.text(-0.012, m * ROWS_PER_MODEL, MODEL_DISPLAY[model], transform=beside,
                ha="right", va="center", fontsize=11.5, fontweight="bold")
        for s, (scheme, label) in enumerate(POINT_SAMPLING_SCHEMES):
            y = scheme_row(m, s)
            row = stats[(stats["model"] == model) & (stats["scheme"] == scheme)].iloc[0]
            ax.plot([row["ci_low"], row["ci_high"]], [y, y], color=color,
                    linewidth=FOREST_CI_LINEWIDTH, solid_capstyle="butt", zorder=2)
            is_main = main[(model, scheme)]
            ax.scatter([row["delta_auc"]], [y], s=FOREST_MARKER_SIZE,
                       facecolor=color if is_main else "white", edgecolor=color,
                       linewidths=FOREST_MARKER_EDGEWIDTH, zorder=3)
            ax.text(1.015, y, f"{row['datasets_best']}/{row['datasets_total']}",
                    transform=beside, ha="left", va="center", fontsize=11)
            ticks.append(y)
            labels.append(label)
    ax.text(1.015, 0, "Best on", transform=beside, ha="left", va="center",
            fontsize=11, color=SECONDARY_INK)

    ax.set_yticks(ticks, labels)
    ax.set_ylim(N_ROWS - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(float(stats["ci_low"].min()) - 0.3, float(stats["ci_high"].max()) + 0.3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel("Refinement AUC relative to the best setting (Dice points)",
                  fontsize=11.5, labelpad=8)


def legend_groups() -> list[tuple[str, list[Line2D]]]:
    def circle(face: str, label: str) -> Line2D:
        return Line2D([0], [0], linestyle="None", marker="o", markersize=LEGEND_MARKER_SIZE,
                      markerfacecolor=face, markeredgecolor=LEGEND_INK,
                      markeredgewidth=LEGEND_MARKER_EDGEWIDTH, label=label)

    return [(
        "",
        [
            circle(LEGEND_INK, "Best configuration"),
            circle("white", "Other configuration"),
            Line2D([0], [0], color=LEGEND_INK, linewidth=LEGEND_LINEWIDTH,
                   label="95% confidence interval across datasets"),
        ],
    )]


def plot(table: pd.DataFrame, dataset_auc: pd.DataFrame, output_dir: Path) -> FigurePaths:
    plt.rcParams.update(style.rcparams())
    stats = auc_stats(dataset_auc)
    main = {
        (model, scheme): bool(flag)
        for (model, scheme), flag in table.groupby(["model", "scheme"])["main_text"].first().items()
    }

    fig = plt.figure(figsize=(style.FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), dpi=style.FIGURE_DPI)
    legend_gs = fig.add_gridspec(
        1, 1, left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT, top=0.985, bottom=0.950
    )
    auc_ax = fig.add_subplot(
        fig.add_gridspec(1, 1, left=0.165, right=0.915, top=0.905, bottom=0.085)[0]
    )
    draw_auc_panel(auc_ax, stats, main)

    # Single panel: no letter.
    style.apply_journal_style(fig, {}, mirror_static_ylabel=False)
    style.draw_legend_band(fig, legend_gs[0], legend_groups(), ncol=3, frame_full_width=True)

    scheme_of = dict(zip(table["strategy"], table["scheme"]))
    dense = point_sampling_dense(table, dense_n_datasets(INPUT_DIR), dense_auc(INPUT_DIR))
    dense = (
        dense.assign(scheme=dense["strategy"].map(scheme_of))
        .merge(stats, on=["model", "scheme"])
        .drop(columns="scheme")
        .round(4)
    )
    return style.export(fig, {"_data": dense}, output_dir, FILENAME_PREFIX, EXPORT_SUBDIR)


def create(input_dir: Path, output_dir: Path) -> FigurePaths:
    table = build_point_sampling_table(input_dir)
    dataset_auc = build_point_sampling_dataset_auc(input_dir, table)
    with model_palette(MODEL_COLORS_HYBRID):
        return plot(table, dataset_auc, output_dir)
