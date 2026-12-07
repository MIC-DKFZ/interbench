"""Fig. 3: single prompts and point refinement on the 31 evaluation datasets.

Four panels: static point and static box Dice per dataset (a, b), the point
refinement curves (c), and nnInteractive's interaction types (d).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.text as mtext
import pandas as pd

import style
from config import (
    BOX_3D_MODELS, INPUT_DIR, ITERATION_TYPES_INPUT, MODEL_COLORS_HYBRID, SINGLE_SLICE_BOX_MODELS,
    THREE_D_POINT_MODELS, TWO_D_BOX_MODELS, TWO_D_MODELS, FigurePaths, model_palette,
)
from panels import (
    FOOTNOTE_MARK,
    draw_box_stat_legend, draw_boxplot_panel, draw_point_legend,
    draw_prompting_style_panel, draw_refinement_panel,
)
from tables import build_table, curve_dense_table, dense_auc, dense_n_datasets, static_dense_table

FILENAME_PREFIX = "Fig3_benchmark"
EXPORT_SUBDIR = FILENAME_PREFIX
# The panel block keeps the geometry it had on a 165 mm page; the extra height
# is a strip at the foot of the figure for the note below panel b.
PANEL_BLOCK_MM = 165.0
FOOTNOTE_STRIP_MM = 7.5
FIGURE_HEIGHT_MM = PANEL_BLOCK_MM + FOOTNOTE_STRIP_MM
FIGURE_HEIGHT_IN = FIGURE_HEIGHT_MM / style.MM_PER_INCH

# nninteractive_3dbbox loads a different checkpoint from nninteractive
# (see models/registry.py), so the 3D box column is a different model.
FOOTNOTE_MODELS = {"nninteractive_3dbbox"}
FOOTNOTE = "A separate nnInteractive variant trained to accept a 3D box."
FOOTNOTE_FONTSIZE = 9.5
# The footnote marker, in the panel and before the footnote: Urbanist's asterisk is
# small for its point size, so it is set above the 7 pt text cap, in final points
# (applied after the style pass, which would clamp it). Before the footnote it is
# lowered to sit at cap height and the text is indented past it.
FOOTNOTE_MARK_PT = 11.0
FOOTNOTE_MARK_DROP_MM = 0.9
FOOTNOTE_INDENT_MM = 2.6
PANEL_COLUMN_WSPACE = 0.18

PANEL_LETTERS = {
    "Static point": ("a", "Static point"),
    "Static box": ("b", "Static box"),
    "(B) Interactive point refinement": ("c", "Interactive point refinement"),
    "(C) Interaction types": ("d", "Interaction types"),
}


def _draw_static_panels(fig: plt.Figure, cell, table: pd.DataFrame) -> None:
    grid = cell.subgridspec(1, 2, wspace=PANEL_COLUMN_WSPACE)
    point_ax = fig.add_subplot(grid[0, 0])
    box_ax = fig.add_subplot(grid[0, 1])
    point_models = style.in_legend_order(TWO_D_MODELS) + style.in_legend_order(THREE_D_POINT_MODELS)
    box_models = (
        style.in_legend_order(TWO_D_BOX_MODELS)
        + style.in_legend_order(SINGLE_SLICE_BOX_MODELS)
        + style.in_legend_order(BOX_3D_MODELS)
    )
    point_table = table[table["subplot"] == "Static point"]
    box_table = table[(table["subplot"] == "Static box") | (table["panel"] == "Static box")]

    draw_boxplot_panel(
        point_ax, point_table, models=point_models,
        group_spans=[("Point per slice", 1, len(TWO_D_MODELS)), ("Point", len(TWO_D_MODELS) + 1, len(point_models))],
        show_ylabel=True, x_axis_slots=len(point_models),
    )
    draw_boxplot_panel(
        box_ax, box_table, models=box_models,
        group_spans=[
            ("2D box per slice", 1, len(TWO_D_BOX_MODELS)),
            ("2D box", len(TWO_D_BOX_MODELS) + 1, len(TWO_D_BOX_MODELS) + len(SINGLE_SLICE_BOX_MODELS)),
            ("3D box", len(TWO_D_BOX_MODELS) + len(SINGLE_SLICE_BOX_MODELS) + 1, len(box_models)),
        ],
        show_ylabel=False, x_axis_slots=len(point_models),
        marked_models=FOOTNOTE_MODELS,
    )
    draw_box_stat_legend(point_ax, loc="upper left")
    point_ax.set_title("Static point", fontsize=14, fontweight="bold", pad=8)
    box_ax.set_title("Static box", fontsize=14, fontweight="bold", pad=8)
    bbox = point_ax.get_position(fig)
    right_bbox = box_ax.get_position(fig)
    fig.text((bbox.x0 + right_bbox.x1) / 2, bbox.y1 + 0.025, "(A) Static Prompt Performance", ha="center", va="bottom", fontsize=14, fontweight="bold")


def _from_top(fraction: float) -> float:
    """A fraction measured on the 165 mm panel block, placed on the taller page."""
    return 1.0 - (1.0 - fraction) * PANEL_BLOCK_MM / FIGURE_HEIGHT_MM


def plot(
    table: pd.DataFrame,
    output_dir: Path,
    input_dir: Path = INPUT_DIR,
    iteration_types_input: Path = ITERATION_TYPES_INPUT,
    filename_prefix: str = FILENAME_PREFIX,
    interaction_types: bool = True,
) -> FigurePaths:
    """``input_dir`` / ``iteration_types_input``: the summaries the table was built
    from (dataset counts and AUC of the exported curves). ``filename_prefix`` names
    the files and the export folder. ``interaction_types=False`` leaves out panel d;
    panel c then spans the full width."""
    plt.rcParams.update(style.rcparams())

    fig = plt.figure(figsize=(style.FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), dpi=style.FIGURE_DPI)
    legend_gs = fig.add_gridspec(
        1, 1, left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT,
        top=_from_top(0.985), bottom=_from_top(0.945),
    )
    outer = fig.add_gridspec(
        2, 1, height_ratios=[1.0, 1.15],
        left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT,
        top=_from_top(0.885),
        bottom=(0.07 * PANEL_BLOCK_MM + FOOTNOTE_STRIP_MM) / FIGURE_HEIGHT_MM,
        hspace=0.30,
    )
    _draw_static_panels(fig, outer[0], table)
    if interaction_types:
        bottom = outer[1].subgridspec(1, 2, wspace=PANEL_COLUMN_WSPACE)
        point_ax = fig.add_subplot(bottom[0, 0])
        style_ax = fig.add_subplot(bottom[0, 1])
        draw_prompting_style_panel(style_ax, table[table["panel"] == "prompting_style_comparison"])
        style_ax.set_title("(C) Interaction types", fontsize=14, fontweight="bold", pad=10)
    else:
        point_ax = fig.add_subplot(outer[1])
        table = table[table["panel"] != "prompting_style_comparison"]
    draw_refinement_panel(point_ax, table[table["panel"] == "point_interactive"])

    footnote_y = 3.2 / FIGURE_HEIGHT_MM
    fig.text(
        style.MARGIN_LEFT, footnote_y - FOOTNOTE_MARK_DROP_MM / FIGURE_HEIGHT_MM, FOOTNOTE_MARK,
        ha="left", va="baseline", fontsize=FOOTNOTE_FONTSIZE,
        color="#555555",
    )
    fig.text(
        style.MARGIN_LEFT + FOOTNOTE_INDENT_MM / (style.FIGURE_WIDTH_IN * style.MM_PER_INCH),
        footnote_y, FOOTNOTE,
        ha="left", va="baseline", fontsize=FOOTNOTE_FONTSIZE, color="#555555",
    )

    style.apply_journal_style(fig, PANEL_LETTERS, mirror_static_ylabel=True)
    for text in fig.findobj(mtext.Text):
        if text.get_text() == FOOTNOTE_MARK:
            text.set_fontsize(FOOTNOTE_MARK_PT)
    style.draw_model_legend(fig, legend_gs[0], frame_full_width=True)

    tables = {
        "_data": static_dense_table(table),
        "_curves": curve_dense_table(
            table,
            dense_n_datasets(input_dir, iteration_types_input),
            dense_auc(input_dir, iteration_types_input),
        ),
    }
    return style.export(fig, tables, output_dir, filename_prefix, filename_prefix)


def create(input_dir: Path, output_dir: Path) -> FigurePaths:
    table = build_table(input_dir)
    with model_palette(MODEL_COLORS_HYBRID):
        return plot(table, output_dir)
