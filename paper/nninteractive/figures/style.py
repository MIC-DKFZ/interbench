"""Journal styling: page size, text sizes, the shared model legend and export.

Figures are drawn at an 18-inch working size using the sizes the exploratory
plots used, then ``apply_journal_style`` scales the whole figure down to the journal's
specification in one pass. That keeps the drawing code free of magic numbers.

Journal requirements this enforces:
  * 180 mm double-column width (89 mm single, 247 mm maximum height),
  * text between 5 and 7 pt at final size - here 6-7 pt,
  * line weights at or above 0.25 pt,
  * Type 42 fonts in the PDF (matplotlib's Type 3 default is rejected),
  * all text in Urbanist (must be installed; ``rcparams`` stops otherwise),
  * lowercase bold panel letters.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Collection

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from config import (
    FIGURE_DPI, PNG_EXPORT_DPI, FigurePaths, LEGEND_MODEL_ALIASES,
    LEGEND_MODEL_ORDER, MODEL_COLORS, MODEL_DISPLAY, THREE_D_POINT_MODELS,
    TWO_D_MODELS,
)

# --- Page ---------------------------------------------------------------
MM_PER_INCH = 25.4
JOURNAL_WIDTH_MM = 180.0
FIGURE_WIDTH_IN = JOURNAL_WIDTH_MM / MM_PER_INCH
MARGIN_LEFT, MARGIN_RIGHT = 0.075, 0.985
EXPORT_FORMATS = ("png", "svg", "pdf")

# --- Text: the source hierarchy (9-14 pt) maps onto the journal's 6-7 pt ------
FONT_MIN_PT, FONT_MAX_PT = 6.0, 7.0
SOURCE_FONT_MIN, SOURCE_FONT_MAX = 9.0, 14.0

# --- Marks: scaled down with the page, with floors ----------------------
SCALE = FIGURE_WIDTH_IN / 18.0
MIN_LINEWIDTH = 0.3
LINE_BOOST = 1.20
MARKER_BOOST = 1.45
GRIDLINE_MIN = 0.45

# --- Shared model legend -------------------------------------------------
LEGEND_NAME_FONTSIZE = 7.0
LEGEND_ENTRY_FONTSIZE = 6.2
LEGEND_SWATCH_SIZE = 5.0
LEGEND_FRAME_LINEWIDTH = 0.5
LEGEND_LABEL_GAP = 0.010
LEGEND_GROUP_GAP = 0.030
LEGEND_FRAME_PAD_X = 0.008
LEGEND_FRAME_PAD_Y = 0.10
LEGEND_NCOL = 3

PANEL_LETTER_RE = re.compile(r"^\(([A-Z])\)\s*")
# A grouping heading above sub-panels, dropped in favour of per-panel letters.
UMBRELLA_TITLE_PREFIX = "(A)"


def _journal_fontsize(size: float) -> float:
    """Map a source font size onto the 5-7 pt band, preserving the hierarchy."""
    if SOURCE_FONT_MAX == SOURCE_FONT_MIN:
        return FONT_MIN_PT
    frac = (size - SOURCE_FONT_MIN) / (SOURCE_FONT_MAX - SOURCE_FONT_MIN)
    scaled = FONT_MIN_PT + frac * (FONT_MAX_PT - FONT_MIN_PT)
    return min(max(scaled, FONT_MIN_PT), FONT_MAX_PT)

def _to_panel_letter(text: str) -> str:
    """``"(A) Static Prompt Performance"`` -> ``"a  Static Prompt Performance"``."""
    match = PANEL_LETTER_RE.match(text)
    if not match:
        return text
    return f"{match.group(1).lower()}  {text[match.end():]}"

def _restyle_text(artist) -> None:
    artist.set_fontsize(_journal_fontsize(artist.get_fontsize()))
    artist.set_text(_to_panel_letter(artist.get_text()))

def _restyle_line(line: Line2D) -> None:
    line.set_linewidth(max(line.get_linewidth() * SCALE * LINE_BOOST, MIN_LINEWIDTH))
    if line.get_marker() not in (None, "None", ""):
        line.set_markersize(line.get_markersize() * SCALE * MARKER_BOOST)
        line.set_markeredgewidth(max(line.get_markeredgewidth() * SCALE, 0.2))

def _restyle_axes(ax: plt.Axes) -> None:
    for line in ax.get_lines():
        _restyle_line(line)
    for collection in ax.collections:
        if isinstance(collection, PathCollection):
            # Marker size is an area, so it scales with the square of the factor.
            collection.set_sizes(
                [s * (SCALE * MARKER_BOOST) ** 2 for s in collection.get_sizes()]
            )
        collection.set_linewidth(
            [max(w * SCALE, 0.2) for w in collection.get_linewidth()]
        )
    for patch in ax.patches:
        if isinstance(patch, Patch):
            patch.set_linewidth(
                max(patch.get_linewidth() * SCALE * LINE_BOOST, MIN_LINEWIDTH)
            )

    for spine in ax.spines.values():
        spine.set_linewidth(max(spine.get_linewidth() * SCALE * LINE_BOOST, 0.25))
    for axis in (ax.xaxis, ax.yaxis):
        for gridline in axis.get_gridlines():
            # Gridlines get their own floor: the geometric scale alone leaves them
            # too faint to read at 180 mm.
            gridline.set_linewidth(max(gridline.get_linewidth() * SCALE, 0.45))
    ax.tick_params(
        labelsize=_journal_fontsize(11.0),
        width=max(0.8 * SCALE, 0.25),
        length=2.4,
        pad=1.5,
    )
    # The boxplot panels tick once per model but label none of them - the group
    # labels below the axis do that job - so the marks carry no information.
    labels = ax.get_xticklabels()
    if labels and not any(label.get_text().strip() for label in labels):
        ax.tick_params(axis="x", length=0)

    # set_title(loc=...) writes to one of three artists; restyle whichever is used.
    for loc in ("left", "center", "right"):
        title = ax.get_title(loc=loc)
        if title:
            ax.set_title(
                _to_panel_letter(title),
                loc=loc,
                fontsize=_journal_fontsize(14.0),
                fontweight="bold",
                pad=3.0,
            )
    ax.xaxis.label.set_fontsize(_journal_fontsize(11.5))
    ax.yaxis.label.set_fontsize(_journal_fontsize(11.5))
    ax.xaxis.labelpad = 2.5
    ax.yaxis.labelpad = 2.5

    for text in ax.texts:
        _restyle_text(text)

    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_fontsize(LEGEND_ENTRY_FONTSIZE)
        if legend.get_title() is not None:
            legend.get_title().set_fontsize(LEGEND_NAME_FONTSIZE)
        legend.get_frame().set_linewidth(LEGEND_FRAME_LINEWIDTH)
        for handle in legend.legend_handles:
            if isinstance(handle, Line2D):
                _restyle_line(handle)

def _mirror_static_ylabel(fig: plt.Figure) -> None:
    """Label panel b's y-axis too.

    It shares its scale with panel a so the label is redundant, but every other
    panel carries one and the four read more consistently with it.
    """
    by_title = {ax.get_title(loc="center").strip(): ax for ax in fig.axes}
    source, target = by_title.get("Static point"), by_title.get("Static box")
    if source is not None and target is not None and not target.get_ylabel():
        target.set_ylabel(source.get_ylabel())

def _relabel_panels(fig: plt.Figure, panel_letters: dict[str, tuple[str, str]]) -> None:
    """Give every plot its own bold lowercase letter, keeping its description.

    Runs before the size pass, while the titles still carry the source wording.
    """
    for text in list(fig.texts):
        if text.get_text().strip().startswith(UMBRELLA_TITLE_PREFIX):
            text.remove()

    for ax in fig.axes:
        entry = panel_letters.get(ax.get_title(loc="center").strip())
        if entry is None:
            continue
        letter, description = entry
        # The centred title is replaced by a left-aligned one, so clear it first:
        # matplotlib keeps a separate artist per location.
        ax.set_title("", loc="center")
        ax.set_title(
            f"{letter}  {description}",
            loc="left",
            fontsize=_journal_fontsize(14.0),
            fontweight="bold",
            pad=3.0,
        )

def apply_journal_style(
    fig: plt.Figure,
    panel_letters: dict[str, tuple[str, str]],
    *,
    mirror_static_ylabel: bool = True,
) -> None:
    """Resize a figure drawn at the 18-inch working size down to the journal's specs."""
    if mirror_static_ylabel:
        _mirror_static_ylabel(fig)
    _relabel_panels(fig, panel_letters)
    for ax in fig.axes:
        _restyle_axes(ax)
    for text in fig.texts:
        _restyle_text(text)

def export(
    fig: plt.Figure,
    tables: dict[str, pd.DataFrame],
    output_dir: Path,
    filename_prefix: str,
    subdir: str,
    notes: dict[str, str] | None = None,
) -> FigurePaths:
    """Write the figure as png/svg/pdf plus its tables, all in one folder.
    ``notes``: file suffix -> Markdown text written beside them (e.g. ``_timings``)."""
    folder = output_dir / subdir if subdir else output_dir
    folder.mkdir(parents=True, exist_ok=True)
    paths = FigurePaths(
        png=folder / f"{filename_prefix}.png",
        pdf=folder / f"{filename_prefix}.pdf",
        csv=folder / f"{filename_prefix}_data.csv",
    )
    for suffix, frame in tables.items():
        frame.to_csv(folder / f"{filename_prefix}{suffix}.csv", index=False)
    for suffix, text in (notes or {}).items():
        (folder / f"{filename_prefix}{suffix}.md").write_text(text)
    # No tight bbox: it crops to the content and the page would no longer be
    # exactly 180 mm wide. The gridspec margins already set the white border.
    for fmt in EXPORT_FORMATS:
        fig.savefig(folder / f"{filename_prefix}.{fmt}", dpi=PNG_EXPORT_DPI if fmt == "png" else None)
    plt.close(fig)
    return paths

# Every paper figure is set in Urbanist (https://fonts.google.com/specimen/Urbanist).
FONT = "Urbanist"


def require_font(name: str = FONT) -> None:
    """Stop if the figure font is not installed: matplotlib would silently fall back to DejaVu Sans."""
    from matplotlib import font_manager
    try:
        font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)
    except ValueError:
        raise RuntimeError(
            f"Font '{name}' not found by matplotlib. Install it (static TTFs from "
            f"https://fonts.google.com/specimen/{name}, e.g. into ~/.local/share/fonts, then fc-cache -f) and "
            f"rebuild matplotlib's font cache once: "
            f"python -c 'import matplotlib.font_manager as fm; fm._load_fontmanager(try_read_cache=False)'"
        ) from None


def rcparams() -> dict:
    """Shared journal rcParams: Urbanist, white ground, embeddable fonts."""
    require_font()
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans"],
        # Log-axis tick labels (10^n) are mathtext: draw them in the same font.
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.sf": FONT,
        "mathtext.cal": FONT,
        "axes.labelcolor": "#222222",
        "text.color": "#222222",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        # Journals reject matplotlib's default Type 3 fonts.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        # Keep SVG text as text so the file stays editable in Illustrator
        # or Inkscape rather than being flattened to outlines.
        "svg.fonttype": "none",
    }

def in_legend_order(models: list[str]) -> list[str]:
    """Sort one group of models into side-legend order; unlisted models keep their place."""
    def key(model: str) -> tuple[int, int]:
        name = LEGEND_MODEL_ALIASES.get(model, model)
        if name in LEGEND_MODEL_ORDER:
            return (0, LEGEND_MODEL_ORDER.index(name))
        return (1, models.index(model))

    return sorted(models, key=key)

def column_major(items: list, ncol: int) -> list:
    """Reorder ``items`` so matplotlib's column-major legend fill displays them
    left-to-right, top-to-bottom across ``ncol`` columns."""
    n = len(items)
    nrows, num_large = divmod(n, ncol)
    col_sizes = [nrows + 1] * num_large + [nrows] * (ncol - num_large)
    max_rows = max(col_sizes) if col_sizes else 0

    grid = [[None] * ncol for _ in range(max_rows)]
    k = 0
    for row in range(max_rows):
        for col in range(ncol):
            if row < col_sizes[col]:
                grid[row][col] = k
                k += 1

    order = [grid[row][col] for col in range(ncol) for row in range(max_rows) if grid[row][col] is not None]
    return [items[i] for i in order]

def draw_model_legend(
    fig: plt.Figure,
    cell,
    *,
    swatch_size: float = LEGEND_SWATCH_SIZE,
    hidden_models: Collection[str] = (),
    **band_kwargs,
) -> None:
    """One legend band across the top: a block of swatches for the 2D methods and
    one for the volumetric methods, each with its name set to the left.

    ``hidden_models`` are left out, for models a given figure does not show - but
    each block is still laid out at the width it would have with every model
    listed, so dropping one does not shift the block beside it. The remaining
    keyword arguments go to ``draw_legend_band``.
    """
    groups = [
        ("2D methods", in_legend_order(TWO_D_MODELS + ["medsam"])),
        ("Volumetric methods", in_legend_order(THREE_D_POINT_MODELS)),
    ]

    def swatch(model: str) -> Line2D:
        return Line2D(
            [0], [0],
            linestyle="None",
            marker="s",
            markersize=swatch_size,
            color=MODEL_COLORS[model],
            label=MODEL_DISPLAY[model],
        )

    draw_legend_band(
        fig, cell,
        [(title, [swatch(m) for m in models if m not in hidden_models]) for title, models in groups],
        reserved_groups=[[swatch(m) for m in models] for _title, models in groups],
        **band_kwargs,
    )

def draw_legend_band(
    fig: plt.Figure,
    cell,
    groups: list[tuple[str, list[Line2D]]],
    *,
    reserved_groups: list[list[Line2D]] | None = None,
    ncol: int = LEGEND_NCOL,
    name_fontsize: float = LEGEND_NAME_FONTSIZE,
    entry_fontsize: float = LEGEND_ENTRY_FONTSIZE,
    frame_linewidth: float = LEGEND_FRAME_LINEWIDTH,
    label_gap: float = LEGEND_LABEL_GAP,
    group_gap: float = LEGEND_GROUP_GAP,
    frame_pad_x: float = LEGEND_FRAME_PAD_X,
    frame_pad_y: float = LEGEND_FRAME_PAD_Y,
    frame_full_width: bool = False,
    handlelength: float | None = None,
) -> None:
    """A framed legend band: each group is a block of ``ncol`` columns of handles
    with its name set to the left, and the blocks sit together, centred.

    ``ncol`` is an int for every block or a list with one per group.
    ``reserved_groups``, when given, holds the handles each block is measured
    with, so a block can keep a wider width than what it draws. Draw it last:
    it measures the rendered text, so the sizes have to be final.
    """
    ax = fig.add_subplot(cell)
    ax.axis("off")
    ncols = ncol if isinstance(ncol, list) else [ncol] * len(groups)

    def block(handles: list[Line2D], columns: int):
        return ax.legend(
            handles=column_major(handles, columns),
            loc="center left",
            bbox_to_anchor=(0.0, 0.5),
            ncol=columns,
            frameon=False,
            fontsize=entry_fontsize,
            handlelength=handlelength,
            handletextpad=0.4,
            columnspacing=1.5,
            labelspacing=0.5,
            borderaxespad=0.0,
            borderpad=0.0,
        )

    drawn, reserved = [], []
    for index, (title, handles) in enumerate(groups):
        legend = block(handles, ncols[index])
        ax.add_artist(legend)
        # An off-screen copy, measured only to reserve the block's full width.
        probe = block(reserved_groups[index] if reserved_groups else handles, ncols[index])
        probe.set_visible(False)
        ax.add_artist(probe)
        reserved.append(probe)
        label = ax.text(
            0.0, 0.5, title,
            transform=ax.transAxes,
            ha="left", va="center",
            fontsize=name_fontsize, fontweight="bold",
        )
        drawn.append((label, legend))

    # Measure, then lay the blocks out side by side and centre the pair.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_axes = ax.transAxes.inverted()

    def width(artist) -> float:
        bbox = artist.get_window_extent(renderer)
        return to_axes.transform((bbox.x1, 0))[0] - to_axes.transform((bbox.x0, 0))[0]

    widths = [
        (width(label), width(probe))
        for (label, _legend), probe in zip(drawn, reserved)
    ]
    for probe in reserved:
        probe.remove()
    total = sum(lw + label_gap + gw for lw, gw in widths) + group_gap * (len(drawn) - 1)

    x = max(0.0, (1.0 - total) / 2.0)
    for (label, legend), (label_w, legend_w) in zip(drawn, widths):
        label.set_x(x)
        x += label_w + label_gap
        legend.set_bbox_to_anchor((x, 0.5), transform=ax.transAxes)
        x += legend_w + group_gap

    # Frame the band, sized to what was actually drawn.
    fig.canvas.draw()
    corners = []
    for label, legend in drawn:
        for artist in (label, legend):
            bbox = artist.get_window_extent(renderer)
            corners.append(to_axes.transform((bbox.x0, bbox.y0)))
            corners.append(to_axes.transform((bbox.x1, bbox.y1)))
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    # frame_full_width spans the axes exactly, so the frame lines up with the
    # panel axes below it instead of hugging the text.
    frame_x0 = 0.0 if frame_full_width else min(xs) - frame_pad_x
    frame_w = 1.0 if frame_full_width else (max(xs) - min(xs)) + 2 * frame_pad_x
    ax.add_patch(
        Rectangle(
            (frame_x0, min(ys) - frame_pad_y),
            frame_w,
            (max(ys) - min(ys)) + 2 * frame_pad_y,
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="#333333",
            linewidth=frame_linewidth,
            zorder=0,
            clip_on=False,
        )
    )
