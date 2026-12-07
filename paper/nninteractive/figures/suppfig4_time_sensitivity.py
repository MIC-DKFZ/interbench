"""Supplementary Fig. 4: Fig. 4 at other assumed times per interaction.

Four panels over the same data as Fig. 4, from 0.5 s to 5 s per human
interaction, on shared axes. 1 s is the assumption used by Fig. 4 in the main
text; 3.9 s is the median interaction time reported in the literature, included
to show the main-text choice is if anything generous to the 2D methods. Both are
named in the caption rather than on the panels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import style
import figure4_annotation_time as annotation_time
from config import INPUT_DIR, MODEL_COLORS_HYBRID, FigurePaths, model_palette
from panels import POINT_MARKER, TWO_D_POINT_LINESTYLE
from tables import (
    build_total_time_table, dense_auc, dense_n_datasets, timings_note, total_time_dense,
)

FILENAME_PREFIX = "SuppFig4_interaction_time_sensitivity"
EXPORT_SUBDIR = FILENAME_PREFIX

SECONDS_PER_INTERACTION = [0.5, 1.0, 3.9, 5.0]
PANEL_COLUMNS, PANEL_ROWS = 2, 2
FIGURE_HEIGHT_MM = 145.0
FIGURE_HEIGHT_IN = FIGURE_HEIGHT_MM / style.MM_PER_INCH
# Four panels carrying ten curves each: thinner marks than the other figures,
# still well above the journal's 0.25 pt floor.
MARK_SCALE = 0.88
# The shared point-style legend is centred between the model band (0.925) and
# the top of the panel titles (~0.861).
STYLE_LEGEND_Y = 0.893


def panel_title(cost: float) -> str:
    return f"Interaction time = {cost:g} s"


PANEL_LETTERS = {
    f"(A) {panel_title(cost)}": (letter, panel_title(cost))
    for letter, cost in zip("abcd", SECONDS_PER_INTERACTION)
}


def plot(table: pd.DataFrame, output_dir: Path) -> FigurePaths:
    plt.rcParams.update(style.rcparams())

    fig = plt.figure(figsize=(style.FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), dpi=style.FIGURE_DPI)
    legend_gs = fig.add_gridspec(
        1, 1, left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT, top=0.985, bottom=0.925
    )
    grid = fig.add_gridspec(
        PANEL_ROWS, PANEL_COLUMNS,
        left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT,
        top=0.835, bottom=0.095, hspace=0.20, wspace=0.10,
    )

    for position, cost in enumerate(SECONDS_PER_INTERACTION):
        row, column = divmod(position, PANEL_COLUMNS)
        ax = fig.add_subplot(grid[row, column])
        annotation_time.draw_panel(ax, table, cost, mark_scale=MARK_SCALE)
        ax.set_title(f"(A) {panel_title(cost)}", fontsize=14, fontweight="bold", pad=10)
        if column == 0:
            ax.set_ylabel("Mean Dice score (%)", fontsize=11.5, labelpad=10)
        else:
            ax.tick_params(labelleft=False)
        # Shared x axis: labels on the bottom row only, so the rows sit close.
        if row == PANEL_ROWS - 1:
            ax.set_xlabel("Estimated total time per object (s, log scale)", fontsize=11.5, labelpad=8)
        else:
            ax.tick_params(labelbottom=False)

    style.apply_journal_style(fig, PANEL_LETTERS, mirror_static_ylabel=False)
    # One figure-level style legend: no corner is free in every panel.
    fig.legend(
        handles=[
            Line2D([0], [0], color="#333333", linewidth=1.32,
                   linestyle=TWO_D_POINT_LINESTYLE, marker=POINT_MARKER,
                   markersize=4.45, markeredgecolor="white", markeredgewidth=0.4),
            Line2D([0], [0], color="#333333", linewidth=1.32, linestyle="-",
                   marker=POINT_MARKER, markersize=4.45,
                   markeredgecolor="white", markeredgewidth=0.4),
        ],
        labels=["Point per slice", "Point"],
        loc="center", bbox_to_anchor=(0.5, STYLE_LEGEND_Y), ncol=2,
        frameon=False, fontsize=style.LEGEND_ENTRY_FONTSIZE,
        handlelength=2.6, handletextpad=0.6, columnspacing=2.4,
    )
    style.draw_model_legend(
        fig, legend_gs[0], frame_full_width=True,
        hidden_models=annotation_time.HIDDEN_MODELS,
    )

    n_datasets = dense_n_datasets(INPUT_DIR)
    auc = dense_auc(INPUT_DIR)
    combined = pd.concat(
        [total_time_dense(table, cost, n_datasets, auc) for cost in SECONDS_PER_INTERACTION],
        ignore_index=True,
    )
    note = timings_note(
        "Supplementary Fig. 4",
        ["One panel per assumed time; every interaction (all curves are point refinement) costs:", "",
         *[f"- {cost:g} s" for cost in SECONDS_PER_INTERACTION]],
        annotation_time.INFERENCE_NOTE,
    )
    return style.export(
        fig, {"_data": combined}, output_dir, FILENAME_PREFIX, EXPORT_SUBDIR,
        notes={"_timings": note},
    )


def create(input_dir: Path, output_dir: Path) -> FigurePaths:
    table = build_total_time_table(input_dir)
    with model_palette(MODEL_COLORS_HYBRID):
        return plot(table, output_dir)
