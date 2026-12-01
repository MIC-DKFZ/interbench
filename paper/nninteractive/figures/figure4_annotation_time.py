"""Figure 4 - Annotation Time.

Dice against total annotation time, where total time = cumulative model
inference time + a fixed cost per human interaction. A 3D method places one
prompt per refinement step; a 2D method places one per slice, so each of its
steps costs TWO_D_INTERACTION_X interactions.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import style
from config import INPUT_DIR, MODEL_COLORS_HYBRID, FigurePaths, model_palette
from panels import POINT_MARKER, draw_point_curve_panel, draw_point_legend
from tables import (
    build_total_time_table, dense_auc, dense_n_datasets, timings_note, total_time_dense,
    with_total_time,
)

FILENAME_PREFIX = "Figure4 - Annotation Time"
EXPORT_SUBDIR = FILENAME_PREFIX

SECONDS_PER_INTERACTION = 1.0
FIGURE_HEIGHT_MM = 90.0
FIGURE_HEIGHT_IN = FIGURE_HEIGHT_MM / style.MM_PER_INCH

# The sensitivity figure keeps one shared range across its six panels; this
# figure shows a single assumption, so it is fitted to its own data.
X_LIMITS = (0.4, 5000)
X_MARGIN = (0.8, 1.3)  # multiplicative padding on a log axis
# For the timings note written beside the annotation-time figures.
INFERENCE_NOTE = (
    "Recorded per prediction on the timed host group (one GPU type, exclusive GPU) and "
    "summed over the steps. nnInteractive's point curve is the 3D / 3D sampling scheme, "
    "which ran untimed; its inference time is taken from the timed all axes / 3D run."
)
# MedSAM has no point strategy, so it appears in neither figure.
HIDDEN_MODELS = {"medsam"}


def draw_panel(
    ax: plt.Axes,
    table: pd.DataFrame,
    seconds_per_interaction: float,
    mark_scale: float = 1.0,
    x_limits: tuple[float, float] | None = X_LIMITS,
    marker: str = POINT_MARKER,
) -> None:
    rows = with_total_time(table, seconds_per_interaction)
    draw_point_curve_panel(
        ax, rows, "total_time_s", x_scale="log", mark_scale=mark_scale, marker=marker
    )
    if x_limits is None:
        values = rows["total_time_s"]
        x_limits = (values.min() * X_MARGIN[0], values.max() * X_MARGIN[1])
    ax.set_xlim(*x_limits)


def plot(table: pd.DataFrame, output_dir: Path) -> FigurePaths:
    plt.rcParams.update(style.rcparams())

    fig = plt.figure(figsize=(style.FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), dpi=style.FIGURE_DPI)
    legend_gs = fig.add_gridspec(
        1, 1, left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT, top=0.98, bottom=0.90
    )
    grid = fig.add_gridspec(
        1, 1, left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT, top=0.86, bottom=0.13
    )
    ax = fig.add_subplot(grid[0])

    draw_panel(ax, table, SECONDS_PER_INTERACTION, x_limits=None)
    ax.set_ylabel("Mean Dice score (%)", fontsize=11.5, labelpad=10)
    ax.set_xlabel("Estimated total time per object (s, log scale)", fontsize=11.5, labelpad=8)
    draw_point_legend(ax, "lower right")

    # Single panel, so no panel letter: only multi-panel figures get letters.
    style.apply_journal_style(fig, {}, mirror_static_ylabel=False)
    style.draw_model_legend(
        fig, legend_gs[0], frame_full_width=True, hidden_models=HIDDEN_MODELS
    )

    tables = {
        "_data": total_time_dense(
            table, SECONDS_PER_INTERACTION, dense_n_datasets(INPUT_DIR), dense_auc(INPUT_DIR)
        )
    }
    note = timings_note(
        FILENAME_PREFIX,
        [f"- Every interaction (all curves are point refinement): {SECONDS_PER_INTERACTION:g} s"],
        INFERENCE_NOTE,
    )
    return style.export(
        fig, tables, output_dir, FILENAME_PREFIX, EXPORT_SUBDIR, notes={"_timings": note}
    )


def create(input_dir: Path, output_dir: Path) -> FigurePaths:
    table = build_total_time_table(input_dir)
    with model_palette(MODEL_COLORS_HYBRID):
        return plot(table, output_dir)
