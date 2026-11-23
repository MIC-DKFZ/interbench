"""Reusable panel drawing.

Every figure is assembled from these: a box-plot panel for per-dataset
distributions, a point-curve panel for refinement curves against any x, and the
prompting-style panel. Sizes here are the 18-inch working sizes; ``style.py``
scales them at the end.
"""

from __future__ import annotations

from typing import Collection

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, ScalarFormatter

from config import (
    MODEL_COLORS, MODEL_DISPLAY, PROMPTING_STYLE_COLORS,
    PROMPTING_STYLE_COLORS_CLASSIC, THREE_D_POINT_MODELS, TWO_D_MODELS,
    TWO_D_POINT_MODELS, style_axis,
)

# --- Mark sizes at the 18-inch working size ------------------------------
INTERACTIVE_CURVE_LINEWIDTH = 2.8
INTERACTIVE_CURVE_MARKER_SIZE = 60
INTERACTIVE_LEGEND_POINT_MARKER_SIZE = 7.8
POINT_MARKER = "o"
TWO_D_POINT_LINESTYLE = ":"
# 2D curves recede behind the 3D ones; the fade is baked into the colour so a
# translucent marker cannot darken the line it sits on.
TWO_D_POINT_ALPHA = 0.6
PANEL_BACKGROUND = "white"
# Dice range shared by every curve panel.
REFINEMENT_Y_LIMITS = (10, 95)
# Ticks for the optional square-root x axis, which gets no sensible
# automatic ones.
INTERACTION_TICKS = [1, 10, 25, 50, 100, 200, 300, 400, 500, 600]

# --- Box plots -----------------------------------------------------------
BOX_WIDTH = 0.74
BOX_LINEWIDTH = 2.1
BOX_FACE_ALPHA = 0.18
DOT_JITTER = 0.21
# Footnote marker on a single column, set just above its topmost point.
FOOTNOTE_MARK = "*"
# Urbanist's asterisk is small for its point size. A figure that wants it larger than
# the 7 pt text cap resizes it after style.apply_journal_style.
FOOTNOTE_MARK_FONTSIZE = 14.0
# Off to the upper right of the column: clear of the dots, and off the gridlines
# that a centred marker at the top of the panel would sit on.
FOOTNOTE_MARK_DX = 0.30
FOOTNOTE_MARK_PAD = 1.0
FOOTNOTE_MARK_CEILING = 96.0
WHISKER_LINEWIDTH = 1.9
MEDIAN_LINEWIDTH = 2.1
# Mean drawn alongside the median: same colour, dashed, and wider than the box.
# The overhang is what keeps it readable - in 5 of the 20 boxes the mean and the
# median are within 1 Dice point, where a same-width dashed line would simply
# disappear into the solid median.
# "diamond" draws the mean as a white diamond, "line" as a wide dashed rule.
MEAN_MARK = "diamond"
MEAN_LINEWIDTH = 1.8
MEAN_LINESTYLE = (0, (2.6, 1.7))
MEAN_WIDTH = 0.98
MEAN_MARKER_SIZE = 7.6
MEAN_MARKER_EDGEWIDTH = 1.7
# Neutral fill for the legend key, which stands for no single model.
MEAN_LEGEND_FACE = "#EAEAEA"
# Shorter handle than LEGEND_STYLE's default: this key needs only a stub of the
# median line, and the stub is what sets the box's width.
BOX_STAT_HANDLELENGTH = 1.3
# Darker than the box so the dashes still read where they land on the median.
MEAN_DARKEN = 0.55
GROUP_LABEL_FONTSIZE = 12.5

LEGEND_STYLE = dict(
    frameon=True, fancybox=False, facecolor="white", edgecolor="#333333",
    framealpha=0.94, fontsize=9, handlelength=2.6, handletextpad=0.6,
    labelspacing=0.35, borderpad=0.45,
)
LEGEND_INK = "#333333"
BODY_INK_MARK = "#222222"


def draw_boxplot_panel(
    ax: plt.Axes,
    table: pd.DataFrame,
    *,
    models: list[str],
    group_spans: list[tuple[str, int, int]],
    show_ylabel: bool,
    x_axis_slots: int,
    marked_models: Collection[str] = (),
) -> None:
    positions = np.arange(1, len(models) + 1)
    data = [
        table.loc[table["model"] == model, "dice_percent"].dropna().to_numpy(dtype=float)
        for model in models
    ]

    box = ax.boxplot(
        data,
        positions=positions,
        widths=BOX_WIDTH,
        patch_artist=True,
        showfliers=False,
        showmeans=True,
        meanline=MEAN_MARK == "line",
        medianprops={"linewidth": MEDIAN_LINEWIDTH},
        meanprops={"linewidth": MEAN_LINEWIDTH, "linestyle": MEAN_LINESTYLE},
        whiskerprops={"linewidth": WHISKER_LINEWIDTH},
        capprops={"linewidth": WHISKER_LINEWIDTH},
    )
    for idx, (patch, model) in enumerate(zip(box["boxes"], models)):
        color = MODEL_COLORS[model]
        patch.set_facecolor(to_rgba(color, BOX_FACE_ALPHA))
        patch.set_edgecolor(color)
        patch.set_linewidth(BOX_LINEWIDTH)

        for whisker in box["whiskers"][2 * idx : 2 * idx + 2]:
            whisker.set_color(color)
            whisker.set_linewidth(WHISKER_LINEWIDTH)
        for cap in box["caps"][2 * idx : 2 * idx + 2]:
            cap.set_color(color)
            cap.set_linewidth(WHISKER_LINEWIDTH)
        box["medians"][idx].set_color(color)
        box["medians"][idx].set_linewidth(MEDIAN_LINEWIDTH)
        mean_mark = box["means"][idx]
        if MEAN_MARK == "line":
            mean_mark.set_color(darken(color, MEAN_DARKEN))
            mean_mark.set_linewidth(MEAN_LINEWIDTH)
            mean_mark.set_linestyle(MEAN_LINESTYLE)
            mean_mark.set_xdata(
                [positions[idx] - MEAN_WIDTH / 2, positions[idx] + MEAN_WIDTH / 2]
            )
        else:
            # The box's own colours: its edge, and an opaque match of its fill so
            # the dots behind do not show through the diamond.
            mean_mark.set_marker("D")
            mean_mark.set_markerfacecolor(fade(color, BOX_FACE_ALPHA))
            mean_mark.set_markeredgecolor(color)
            mean_mark.set_markeredgewidth(MEAN_MARKER_EDGEWIDTH)
            mean_mark.set_markersize(MEAN_MARKER_SIZE)
            mean_mark.set_linestyle("None")
        # Above the jittered dots, or the mean is broken up by them.
        mean_mark.set_zorder(5)
        box["medians"][idx].set_zorder(4)

    rng = np.random.default_rng(42)
    for pos, model, values in zip(positions, models, data):
        if len(values) == 0:
            continue
        jitter = rng.uniform(-DOT_JITTER, DOT_JITTER, size=len(values))
        ax.scatter(
            np.full(len(values), pos) + jitter,
            values,
            s=24,
            color=MODEL_COLORS[model],
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
        )

    style_axis(ax)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 100)
    ax.set_xlim(0.45, x_axis_slots + 0.55)
    ax.set_xticks(positions, [""] * len(models))
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlabel("")
    if show_ylabel:
        ax.set_ylabel("Dice score per dataset (%)", fontsize=11.5, labelpad=10)
    else:
        ax.set_ylabel("")

    # Inside the panel, clear of the column's topmost point, so the marker sits
    # with the box it annotates.
    for pos, model, values in zip(positions, models, data):
        if model not in marked_models or len(values) == 0:
            continue
        ax.text(
            pos + FOOTNOTE_MARK_DX,
            min(float(np.max(values)) + FOOTNOTE_MARK_PAD, FOOTNOTE_MARK_CEILING),
            FOOTNOTE_MARK, ha="center", va="center",
            fontsize=FOOTNOTE_MARK_FONTSIZE, color=BODY_INK_MARK, zorder=6,
        )

    for label, start, end in group_spans:
        center = (start + end) / 2
        ax.text(
            center,
            -0.065,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
            color="#222222",
        )

    for _, _, end in group_spans[:-1]:
        ax.axvline(end + 0.5, color="#555555", linewidth=1.0, linestyle=(0, (7, 6)))

def darken(color: str, factor: float) -> tuple[float, float, float]:
    """Blend ``color`` toward black, keeping its hue."""
    return tuple(c * factor for c in to_rgb(color))

def fade(color: str, alpha: float, background: str = PANEL_BACKGROUND) -> tuple[float, float, float]:
    """Blend ``color`` toward ``background``, matching how ``alpha`` would look."""
    rgb = to_rgb(color)
    bg = to_rgb(background)
    return tuple(alpha * c + (1.0 - alpha) * b for c, b in zip(rgb, bg))

def draw_refinement_panel(ax: plt.Axes, table: pd.DataFrame) -> None:
    style_axis(ax)
    ax.grid(axis="x", visible=False)
    for model in TWO_D_MODELS + THREE_D_POINT_MODELS:
        rows = table[table["model"] == model].sort_values("iteration")
        if rows.empty:
            continue
        is_two_d = model in TWO_D_MODELS
        color = fade(MODEL_COLORS[model], TWO_D_POINT_ALPHA) if is_two_d else MODEL_COLORS[model]
        ax.plot(
            rows["iteration"],
            rows["dice_percent"],
            color=color,
            linewidth=INTERACTIVE_CURVE_LINEWIDTH,
            linestyle=TWO_D_POINT_LINESTYLE if is_two_d else "-",
            solid_capstyle="round",
            zorder=2 if is_two_d else 4,
        )
        ax.scatter(
            rows["iteration"],
            rows["dice_percent"],
            color=color,
            marker=POINT_MARKER,
            s=INTERACTIVE_CURVE_MARKER_SIZE,
            edgecolors="white",
            linewidths=0.8,
            zorder=3 if is_two_d else 5,
        )
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(*REFINEMENT_Y_LIMITS)
    ax.set_xticks(range(11))
    ax.set_xlabel("Refinement step", fontsize=11.5, labelpad=8)
    ax.set_ylabel("Mean Dice score (%)", fontsize=11.5, labelpad=10)
    ax.set_title("(B) Interactive point refinement", fontsize=14, fontweight="bold", pad=10)
    legend = ax.legend(
        handles=[
            # Same weights as panel C's legend handles, which come straight from
            # the plotted curves.
            Line2D([0], [0], color="#333333", linewidth=INTERACTIVE_CURVE_LINEWIDTH, linestyle=TWO_D_POINT_LINESTYLE, marker=POINT_MARKER, markersize=INTERACTIVE_LEGEND_POINT_MARKER_SIZE, markeredgecolor="white", markeredgewidth=0.8),
            Line2D([0], [0], color="#333333", linewidth=INTERACTIVE_CURVE_LINEWIDTH, linestyle="-", marker=POINT_MARKER, markersize=INTERACTIVE_LEGEND_POINT_MARKER_SIZE, markeredgecolor="white", markeredgewidth=0.8),
        ],
        labels=["Point per slice", "Point"],
        # No title: the two entries are self-describing.
        loc="lower right",
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#333333",
        framealpha=0.94,
        fontsize=9,
        handlelength=2.6,
        handletextpad=0.6,
        labelspacing=0.35,
        borderpad=0.45,
    )

def style_color(label: str, type_index: int) -> str:
    """Colour for one prompting style: by label when the palette is keyed that way,
    else by slot index."""
    if isinstance(PROMPTING_STYLE_COLORS, dict):
        fallback = PROMPTING_STYLE_COLORS_CLASSIC[type_index % len(PROMPTING_STYLE_COLORS_CLASSIC)]
        return PROMPTING_STYLE_COLORS.get(label, fallback)
    return PROMPTING_STYLE_COLORS[type_index]

def style_order_key(label: str, type_index: int) -> tuple[int, int]:
    """Draw/legend position: follow the palette ramp when the palette is keyed by
    label, so the legend reads light -> dark. Otherwise keep the slot order."""
    if isinstance(PROMPTING_STYLE_COLORS, dict):
        ramp = list(PROMPTING_STYLE_COLORS)
        return (ramp.index(label) if label in ramp else len(ramp), type_index)
    return (type_index, 0)

def draw_prompting_style_panel(ax: plt.Axes, side_table: pd.DataFrame) -> None:
    style_axis(ax)
    ax.grid(axis="x", visible=False)

    indices = sorted(pd.to_numeric(side_table["interaction_index"], errors="coerce").dropna().unique())
    labelled = [
        (idx, str(side_table[side_table["interaction_index"] == idx]["interaction_label"].iloc[0]))
        for idx in indices
        if not side_table[side_table["interaction_index"] == idx].empty
    ]
    for type_index, _label in sorted(labelled, key=lambda kv: style_order_key(kv[1], int(kv[0]))):
        rows = side_table[side_table["interaction_index"] == type_index].sort_values(
            "iteration"
        )
        if rows.empty:
            continue
        color = style_color(str(rows["interaction_label"].iloc[0]), int(type_index))
        ax.plot(
            rows["iteration"],
            rows["dice_percent"],
            color=color,
            linewidth=INTERACTIVE_CURVE_LINEWIDTH,
            marker="o",
            markersize=INTERACTIVE_LEGEND_POINT_MARKER_SIZE,
            markeredgecolor="white",
            markeredgewidth=0.8,
            solid_capstyle="round",
            label=str(rows["interaction_label"].iloc[0]),
        )
        ax.scatter(
            rows["iteration"],
            rows["dice_percent"],
            color=color,
            marker="o",
            s=INTERACTIVE_CURVE_MARKER_SIZE,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )

    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(60, 95)
    ax.set_xticks(range(11))
    ax.set_xlabel("Refinement step", fontsize=11.5, labelpad=8)
    ax.set_ylabel("Mean Dice score (%)", fontsize=11.5, labelpad=10)
    ax.set_title("(C) Interaction types", fontsize=14, fontweight="bold", pad=10)
    legend = ax.legend(
        # No title: the panel title already names the categories.
        loc="lower right",
        ncol=1,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#333333",
        framealpha=0.94,
        fontsize=9.6,
        handlelength=2.6,
        handletextpad=0.65,
        labelspacing=0.42,
        borderpad=0.58,
    )

def line_handle(style: str, marker: str | None = None) -> Line2D:
    return Line2D(
        [0], [0], color=LEGEND_INK, linewidth=2.8, linestyle=style,
        marker=marker or "None", markersize=7.8,
        markeredgecolor="white", markeredgewidth=0.8,
    )

def draw_box_stat_legend(ax: plt.Axes, loc: str = "upper left") -> None:
    """Key for the two summary statistics every box carries.

    Neutral ink, because it stands for all of the models at once.
    """
    ax.legend(
        handles=[
            Line2D([0], [0], color=LEGEND_INK, linewidth=MEDIAN_LINEWIDTH),
            Line2D(
                [0], [0], linestyle="None", marker="D",
                markerfacecolor=MEAN_LEGEND_FACE, markeredgecolor=LEGEND_INK,
                markeredgewidth=MEAN_MARKER_EDGEWIDTH, markersize=MEAN_MARKER_SIZE,
            ),
        ],
        labels=["Median", "Mean"],
        loc=loc,
        **{**LEGEND_STYLE, "handlelength": BOX_STAT_HANDLELENGTH},
    )

def draw_point_legend(ax: plt.Axes, loc: str) -> None:
    """Same two entries as figure 1 panel c, so the point styles read alike."""
    ax.legend(
        handles=[line_handle(TWO_D_POINT_LINESTYLE, POINT_MARKER), line_handle("-", POINT_MARKER)],
        labels=["Point per slice", "Point"],
        loc=loc,
        **LEGEND_STYLE,
    )

def draw_point_curve_panel(
    ax: plt.Axes,
    table: pd.DataFrame,
    x_column: str,
    x_scale: str = "log",
    mark_scale: float = 1.0,
    marker: str = POINT_MARKER,
) -> None:
    """Point prompts only, 2D per-slice and 3D, styled like figure 1 panel c.

    Both panels of this figure share the drawing; only the x axis differs.

    ``x_scale`` "sqrt" is a square-root axis. On a log axis the 3D and 2D clusters
    take equal width - both span 11x, from step 1 to step 11 - which hides the
    54.8x offset between them. A square root keeps both readable while giving the
    3D methods about a tenth of the axis instead of half.
    """
    style_axis(ax)
    ax.grid(axis="x", visible=False)
    for model in TWO_D_POINT_MODELS + THREE_D_POINT_MODELS:
        rows = table[table["model"] == model].sort_values("iteration")
        if rows.empty:
            continue
        is_two_d = model in TWO_D_POINT_MODELS
        color = MODEL_COLORS[model]
        ax.plot(
            rows[x_column], rows["dice_percent"],
            color=color, linewidth=INTERACTIVE_CURVE_LINEWIDTH * mark_scale,
            linestyle=TWO_D_POINT_LINESTYLE if is_two_d else "-",
            solid_capstyle="round", zorder=2 if is_two_d else 4,
        )
        ax.scatter(
            rows[x_column], rows["dice_percent"],
            color=color, marker=marker, s=INTERACTIVE_CURVE_MARKER_SIZE * mark_scale**2,
            edgecolors="white", linewidths=0.8, zorder=3 if is_two_d else 5,
        )

    values = pd.to_numeric(table[x_column], errors="coerce")
    values = values[values > 0]
    if not values.empty:
        ax.set_xlim(float(values.min()) * 0.9, float(values.max()) * 1.08)
    if x_scale == "sqrt":
        ax.set_xscale("function", functions=(np.sqrt, np.square))
        ax.xaxis.set_major_locator(FixedLocator(INTERACTION_TICKS))
        ax.xaxis.set_major_formatter(ScalarFormatter())
    else:
        ax.set_xscale(x_scale)
    ax.set_ylim(*REFINEMENT_Y_LIMITS)
