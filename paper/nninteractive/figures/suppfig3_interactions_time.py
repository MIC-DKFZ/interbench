"""Supplementary Fig. 3: point refinement against interactions and against inference time.

Two panels over the same point-refinement curves: a) how many human interactions
each refinement step costs, b) how much model inference time it costs. The two
costs are borne by different parties, which is why they get separate panels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import style
from config import INPUT_DIR, MODEL_COLORS_HYBRID, FigurePaths, model_palette
from panels import draw_point_curve_panel, draw_point_legend
from tables import build_interaction_table, build_time_table, curve_x_dense, dense_auc, dense_n_datasets

FILENAME_PREFIX = "SuppFig3_interactions_inference_time"
EXPORT_SUBDIR = FILENAME_PREFIX

FIGURE_HEIGHT_MM = 150.0
FIGURE_HEIGHT_IN = FIGURE_HEIGHT_MM / style.MM_PER_INCH
PANEL_COLUMN_WSPACE = 0.18
Y_LIMITS = (10, 95)  # matches the quantitative figure's panel c

INTERACTION_PANEL_TITLE = "Human effort"
# The recorded time is predict_time_s per interaction; the one-off image
# encoding pass is not included, so this is model latency, not annotator time.
TIME_PANEL_TITLE = "Model response time"
PANEL_LETTERS = {
    f"(A) {INTERACTION_PANEL_TITLE}": ("a", INTERACTION_PANEL_TITLE),
    f"(B) {TIME_PANEL_TITLE}": ("b", TIME_PANEL_TITLE),
}
HIDDEN_MODELS = {"medsam"}


def plot(
    interaction_table: pd.DataFrame, time_table: pd.DataFrame, output_dir: Path
) -> FigurePaths:
    plt.rcParams.update(style.rcparams())

    fig = plt.figure(figsize=(style.FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), dpi=style.FIGURE_DPI)
    legend_gs = fig.add_gridspec(
        1, 1, left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT, top=0.985, bottom=0.945
    )
    outer = fig.add_gridspec(
        2, 1, left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT,
        top=0.875, bottom=0.075, hspace=0.34,
    )
    interaction_ax = fig.add_subplot(outer[0])
    time_ax = fig.add_subplot(outer[1])

    draw_point_curve_panel(interaction_ax, interaction_table, "n_interactions")
    draw_point_curve_panel(time_ax, time_table, "cumulative_time_seconds")
    for ax in (interaction_ax, time_ax):
        ax.set_ylim(*Y_LIMITS)
        ax.set_ylabel("Mean Dice score (%)", fontsize=11.5, labelpad=10)
    interaction_ax.set_xlabel(
        "Mean number of interactions (log scale)", fontsize=11.5, labelpad=8
    )
    time_ax.set_xlabel("Cumulative inference time (s, log scale)", fontsize=11.5, labelpad=8)
    draw_point_legend(interaction_ax, "lower right")
    draw_point_legend(time_ax, "upper right")
    interaction_ax.set_title(
        f"(A) {INTERACTION_PANEL_TITLE}", fontsize=14, fontweight="bold", pad=10
    )
    time_ax.set_title(f"(B) {TIME_PANEL_TITLE}", fontsize=14, fontweight="bold", pad=10)

    style.apply_journal_style(fig, PANEL_LETTERS, mirror_static_ylabel=False)
    style.draw_model_legend(
        fig, legend_gs[0], frame_full_width=True, hidden_models=HIDDEN_MODELS
    )

    n_datasets = dense_n_datasets(INPUT_DIR)
    auc = dense_auc(INPUT_DIR)
    tables = {
        "_data": curve_x_dense(
            interaction_table, "a", INTERACTION_PANEL_TITLE,
            "n_interactions", "interactions", n_datasets, auc,
        ),
        "_time": curve_x_dense(
            time_table, "b", TIME_PANEL_TITLE,
            "cumulative_time_seconds", "seconds", n_datasets, auc,
        ),
    }
    return style.export(fig, tables, output_dir, FILENAME_PREFIX, EXPORT_SUBDIR)


def create(input_dir: Path, output_dir: Path) -> FigurePaths:
    interaction_table = build_interaction_table(input_dir)
    time_table = build_time_table(input_dir)
    with model_palette(MODEL_COLORS_HYBRID):
        return plot(interaction_table, time_table, output_dir)
