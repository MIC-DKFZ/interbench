"""Supplementary Fig. 5: the point sampling schemes of the volumetric methods.

Every 3D point model ran four point sampling schemes: where the initial point is
placed, and which error a correction targets. One row per model: left, the mean
Dice curve of every scheme over the refinement steps; right, each run's
refinement AUC as a bar, its value printed above it. Colour encodes the scheme,
not the model. The main-text run is marked above its bar and drawn heavier on
the left.

Every model is shown with its mixed-error runs, except SegVol: its main-text run
uses positive clicks only, so it is shown with both, the false-negative-only
runs as dashed curves and hatched bars.

The AUC is read from the collected summaries, never recomputed. Bars start at
zero on one shared axis, so rows compare directly; the printed values carry
differences too small to see as bar length.

Value labels: each label is the mean of the per-dataset AUCs (the per-dataset
``auc`` column, the source the manuscript text quotes), rounded half up to one
decimal. The dense mean is already rounded to four decimals, so formatting it
directly could print 51.7 for a mean of 51.754 (0.5175 * 100 is 51.7499... in
floating point). Bar heights are the dense AUC.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy

import style
from config import (
    POINT_SAMPLING_INPUT_DIR, MODEL_COLORS_HYBRID, MODEL_DISPLAY, POINT_SAMPLING_COLORS,
    POINT_SAMPLING_SCHEMES, THREE_D_POINT_MODELS, FigurePaths, model_palette,
    style_axis,
)
from panels import BODY_INK_MARK, INTERACTIVE_CURVE_LINEWIDTH, LEGEND_INK, fade
from tables import (
    build_point_sampling_dataset_auc, build_point_sampling_table, dense_auc, dense_n_datasets,
    point_sampling_dense,
)

FILENAME_PREFIX = "SuppFig5_point_schemes"
EXPORT_SUBDIR = FILENAME_PREFIX

# Models shown with both their mixed-error and their false-negative-only runs.
BOTH_ERROR_MODES = ["segvol"]

FIGURE_HEIGHT_MM = 225.0
FIGURE_HEIGHT_IN = FIGURE_HEIGHT_MM / style.MM_PER_INCH
FN_LINESTYLE = (0, (3.0, 1.8))
FN_HATCH = "////"
FN_FACE_ALPHA = 0.35
Y_MARGIN = 0.08
AUC_LIMITS = (0, 100)

# Marks at the 18-inch working size.
MAIN_LINE_SCALE = 1.15
OTHER_LINE_SCALE = 0.8
BAR_WIDTH_SINGLE = 0.56
BAR_WIDTH_PAIR = 0.40
# Distance of each bar of a pair from the slot centre.
PAIR_OFFSET = 0.22
BAR_EDGEWIDTH = 1.2
VALUE_FONTSIZE = 9.0
# Offsets in points at the final size, so the value label and the main-text
# marker keep the same spacing above every bar whatever its height.
VALUE_OFFSET_PT = 1.5
MARKER_OFFSET_PT = 11.0
MAIN_MARKER_SIZE = 55
WHISKER_LINEWIDTH = 1.5
BAND_ALPHA = 0.30

PANEL_LETTERS = {
    f"(A) {MODEL_DISPLAY[model]}": (letter, MODEL_DISPLAY[model])
    for letter, model in zip("abcdefg", THREE_D_POINT_MODELS)
}

# Legend handles are drawn after the style pass, so at their final size.
LEGEND_LINEWIDTH = 1.4
LEGEND_MARKER_SIZE = 4.2


def draw_curves(
    ax: plt.Axes, rows: pd.DataFrame, colors: dict = POINT_SAMPLING_COLORS,
    bands: dict | None = None,
) -> None:
    """``bands`` maps (model, strategy) to (low, high) per step, drawn as a
    shaded range behind that curve."""
    style_axis(ax)
    ax.grid(axis="x", visible=False)
    bands = bands or {}
    extremes = [rows["dice_percent"]]
    for strategy, curve in rows.groupby("strategy", sort=False):
        curve = curve.sort_values("iteration")
        first = curve.iloc[0]
        color = colors[first["scheme"]]
        band = bands.get((first["model"], strategy))
        if band is not None:
            ax.fill_between(curve["iteration"], band[0], band[1],
                            color=fade(color, BAND_ALPHA), linewidth=0, zorder=1)
            extremes += [pd.Series(band[0]), pd.Series(band[1])]
        scale = MAIN_LINE_SCALE if first["main_text"] else OTHER_LINE_SCALE
        ax.plot(
            curve["iteration"], curve["dice_percent"],
            color=color,
            linewidth=INTERACTIVE_CURVE_LINEWIDTH * scale,
            linestyle=FN_LINESTYLE if first["fn_only"] else "-",
            solid_capstyle="round", dash_capstyle="round",
            zorder=4 if first["main_text"] else 2,
        )
    low = min(float(e.min()) for e in extremes)
    high = max(float(e.max()) for e in extremes)
    margin = (high - low) * Y_MARGIN
    ax.set_ylim(low - margin, high + margin)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlim(-0.3, 10.3)
    ax.set_xticks(range(11))


def label_auc(input_dir: Path, table: pd.DataFrame) -> dict[tuple[str, str], float]:
    """(model, strategy) -> unrounded refinement AUC (Dice %) for the value
    labels: the mean of the per-dataset AUCs, which are read, not recomputed."""
    per_dataset = build_point_sampling_dataset_auc(input_dir, table)
    return per_dataset.groupby(["model", "strategy"])["auc"].mean().to_dict()


def format_half_up(value: float) -> str:
    """One decimal, ties rounded up as in the manuscript text. The value is
    first fixed at six decimals so that a binary float just below a tie
    (51.7499999...) does not decide the rounding."""
    return str(Decimal(f"{value:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def draw_bars(
    ax: plt.Axes, rows: pd.DataFrame, auc: dict,
    schemes: list = POINT_SAMPLING_SCHEMES, colors: dict = POINT_SAMPLING_COLORS,
    ranges: dict | None = None, labels: dict | None = None,
) -> None:
    """``ranges`` maps (model, strategy) to the (low, high) AUC whisker drawn on
    that bar. ``labels`` maps (model, strategy) to the unrounded AUC printed
    above the bar (default: the bar's own value)."""
    ranges = ranges or {}
    labels = labels or {}
    style_axis(ax)
    ax.grid(axis="x", visible=False)
    runs = rows.drop_duplicates("strategy")
    paired = runs["fn_only"].nunique() > 1
    width = BAR_WIDTH_PAIR if paired else BAR_WIDTH_SINGLE
    label_at = offset_copy(ax.transData, fig=ax.figure, y=VALUE_OFFSET_PT, units="points")
    marker_at = offset_copy(ax.transData, fig=ax.figure, y=MARKER_OFFSET_PT, units="points")
    for s, (scheme, _label) in enumerate(schemes):
        for _, run in runs[runs["scheme"] == scheme].iterrows():
            x = s + ((PAIR_OFFSET if run["fn_only"] else -PAIR_OFFSET) if paired else 0.0)
            value = auc[(run["model"], run["strategy"])]
            color = colors[scheme]
            ax.bar(
                x, value, width=width,
                color=fade(color, FN_FACE_ALPHA) if run["fn_only"] else color,
                edgecolor=color, linewidth=BAR_EDGEWIDTH,
                hatch=FN_HATCH if run["fn_only"] else None, zorder=2,
            )
            whisker = ranges.get((run["model"], run["strategy"]))
            if whisker is not None:
                ax.plot([x, x], whisker, color=BODY_INK_MARK, linewidth=WHISKER_LINEWIDTH,
                        solid_capstyle="butt", zorder=3)
                value_top = whisker[1]
            else:
                value_top = value
            label = labels.get((run["model"], run["strategy"]), value)
            ax.text(x, value_top, format_half_up(label), transform=label_at, ha="center", va="bottom",
                    fontsize=VALUE_FONTSIZE,
                    fontweight="bold" if run["main_text"] else "normal")
            if run["main_text"]:
                # Directly above the value label.
                ax.scatter([x], [value_top], transform=marker_at, marker="v", s=MAIN_MARKER_SIZE,
                           color=BODY_INK_MARK, linewidths=0, clip_on=False, zorder=4)
    ax.set_ylim(*AUC_LIMITS)
    ax.set_xlim(-0.6, len(schemes) - 0.4)
    ax.set_xticks([])


def legend_groups() -> list[tuple[str, list]]:
    schemes = [
        Line2D([0], [0], color=POINT_SAMPLING_COLORS[scheme], linewidth=LEGEND_LINEWIDTH * 1.6,
               label=label)
        for scheme, label in POINT_SAMPLING_SCHEMES
    ]
    ink = [
        Line2D([0], [0], color=LEGEND_INK, linewidth=LEGEND_LINEWIDTH,
               label="Positive + negative clicks"),
        Line2D([0], [0], color=LEGEND_INK, linewidth=LEGEND_LINEWIDTH, linestyle=FN_LINESTYLE,
               label="Positive clicks only"),
        Line2D([0], [0], linestyle="None", marker="v", markersize=LEGEND_MARKER_SIZE,
               color=BODY_INK_MARK, label="Configuration in Figs. 3 and 4"),
    ]
    return [("Initial point / correction", schemes), ("", ink)]


def plot(table: pd.DataFrame, output_dir: Path) -> FigurePaths:
    plt.rcParams.update(style.rcparams())
    plt.rcParams["hatch.linewidth"] = 0.45
    auc = dense_auc(POINT_SAMPLING_INPUT_DIR)
    labels = label_auc(POINT_SAMPLING_INPUT_DIR, table)

    fig = plt.figure(figsize=(style.FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), dpi=style.FIGURE_DPI)
    legend_gs = fig.add_gridspec(
        1, 1, left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT, top=0.988, bottom=0.958
    )
    grid = fig.add_gridspec(
        len(THREE_D_POINT_MODELS), 2, left=style.MARGIN_LEFT, right=style.MARGIN_RIGHT,
        top=0.925, bottom=0.045, hspace=0.42, wspace=0.20, width_ratios=[1.65, 1.0],
    )

    for r, model in enumerate(THREE_D_POINT_MODELS):
        rows = table[table["model"] == model]
        curve_ax = fig.add_subplot(grid[r, 0])
        bar_ax = fig.add_subplot(grid[r, 1])
        draw_curves(curve_ax, rows)
        draw_bars(bar_ax, rows, auc, labels=labels)
        curve_ax.set_title(f"(A) {MODEL_DISPLAY[model]}", fontsize=14, fontweight="bold", pad=10)
        if r == len(THREE_D_POINT_MODELS) - 1:
            curve_ax.set_xlabel("Refinement step", fontsize=11.5, labelpad=8)
        else:
            curve_ax.tick_params(labelbottom=False)

    # One label per column, centred on the panel stack, instead of six repeats.
    fig.text(0.012, 0.485, "Mean Dice score (%)", rotation=90, ha="left", va="center",
             fontsize=11.5)
    bar_left = grid[0, 1].get_position(fig).x0
    fig.text(bar_left - 0.045, 0.485, "Refinement AUC (Dice %)", rotation=90,
             ha="left", va="center", fontsize=11.5)

    style.apply_journal_style(fig, PANEL_LETTERS, mirror_static_ylabel=False)
    style.draw_legend_band(fig, legend_gs[0], legend_groups(), ncol=[2, 2],
                           frame_full_width=True, handlelength=3.0)

    dense = point_sampling_dense(table, dense_n_datasets(POINT_SAMPLING_INPUT_DIR), auc)
    return style.export(fig, {"_data": dense}, output_dir, FILENAME_PREFIX, EXPORT_SUBDIR)


def create(input_dir: Path, output_dir: Path) -> FigurePaths:
    table = build_point_sampling_table(POINT_SAMPLING_INPUT_DIR, both_error_modes=BOTH_ERROR_MODES)
    with model_palette(MODEL_COLORS_HYBRID):
        return plot(table, output_dir)


if __name__ == "__main__":
    from config import OUTPUT_DIR
    print(create(POINT_SAMPLING_INPUT_DIR, OUTPUT_DIR).png)
