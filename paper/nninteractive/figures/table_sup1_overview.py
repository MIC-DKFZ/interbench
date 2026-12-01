"""Supplementary table 1 - Method overview: prompt support of the benchmarked models.

One column per prompt type, so support can be read down a column, split into 2D
and 3D models.  Entries follow each model's own documentation, not this
repository's wrappers; the asterisk marks where the experiments here were more
restrictive than the model allows.

Rendered in the same style as the figures (180 mm, Urbanist, 6-7 pt, Type 42
fonts) and exported alongside them, with a CSV, a Markdown copy and a LaTeX
copy for typesetting.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import style
from config import FigurePaths

FILENAME_PREFIX = "TableSup1 - Method Overview"
EXPORT_SUBDIR = FILENAME_PREFIX
FIGURE_HEIGHT_MM = 48.0

COLUMNS = ["Model", "Dim", "Point", "Box", "Scribble", "Lasso", "Refinement prompts"]

NONE = "—"
# Supported, with nothing further to say about the form.
YES = ""
MARK_YES = "✓"
MARK_NO = "✗"
MARK_FONT = "DejaVu Sans"  # Urbanist has neither mark
MARK_YES_INK = "#3F7D45"
MARK_NO_INK = "#B4544F"
MARK_GAP = 0.003

ROWS = [
    ("SAM",            "2D", "Per slice",  "2D, per slice",  NONE,             NONE,             "Point"),
    ("SAM2",           "2D", "Per slice",  "2D, per slice",  NONE,             NONE,             "Point"),
    ("SAM3",           "2D", "Per slice",  "2D, per slice",  NONE,             NONE,             "Point"),
    ("SAM-Med2D",      "2D", "Per slice",  "2D, per slice",  NONE,             NONE,             "Point"),
    ("ScribblePrompt", "2D", "Per slice",  "2D, per slice",  "2D, per slice",  NONE,             "Point, scribble, box"),
    ("MedSAM",         "2D", NONE,         "2D, per slice",  NONE,             NONE,             NONE),
    ("SAM2 Video",     "3D", "Per volume", "2D, per volume", NONE,             NONE,             "Point"),
    ("MedSAM2",        "3D", "Per volume", "2D, per volume", NONE,             NONE,             "Point"),
    ("SAM-Med3D",      "3D", "Per volume", NONE,             NONE,             NONE,             "Point"),
    ("SegVol",         "3D", "Per volume *", "3D, per volume", NONE,           NONE,             "Point"),
    ("VISTA3D",        "3D", "Per volume", NONE,             NONE,             NONE,             "Point"),
    ("nnInteractive",  "3D", "Per volume", "2D, per volume", "2D, per volume", "2D, per volume", "Point, box, scribble, lasso"),
]

FOOTNOTES = [
    "* Corrected with positive points only in these experiments; the model accepts negative points.",
]

HEADER_FONTSIZE = 11.5
BODY_FONTSIZE = 11.0
FOOTNOTE_FONTSIZE = 9.0
FOOTNOTE_SPACING = 1.6
COLUMN_GAP = 0.020
TABLE_MARGIN_LEFT, TABLE_MARGIN_RIGHT = 0.012, 0.998
RULE_INK = "#333333"
# Same ink as the structural rules, thinner: it groups rows, it does not bound them.
GROUP_RULE_WIDTH = 0.5
BODY_INK = "#222222"
UNMARKED = {"Model", "Dim"}


def build_table() -> pd.DataFrame:
    return pd.DataFrame(ROWS, columns=COLUMNS)


def _draw(ax: plt.Axes, table: pd.DataFrame) -> dict:
    ax.axis("off")
    rows = list(table.itertuples(index=False))
    line_counts = [max(str(v).count("\n") + 1 for v in row) for row in rows]
    units = 1.6 + sum(line_counts) + len(FOOTNOTES) * FOOTNOTE_SPACING + 0.9
    row_h = 1.0 / units
    header_y = 1.0 - row_h * 0.75

    headers = [ax.text(0.0, header_y, name, transform=ax.transAxes, ha="left",
                       va="center", fontsize=HEADER_FONTSIZE, fontweight="bold",
                       color=BODY_INK) for name in table.columns]
    marks: list[list] = [[] for _ in table.columns]
    labels: list[list] = [[] for _ in table.columns]

    cursor = header_y - row_h * 0.5
    separators, previous_dim = [], None
    for row, lines in zip(rows, line_counts):
        dim = row[table.columns.get_loc("Dim")]
        if previous_dim is not None and dim != previous_dim:
            separators.append(cursor)
        previous_dim = dim
        for col, value in enumerate(row):
            text = str(value)
            y = cursor - row_h * 0.5
            if table.columns[col] in UNMARKED:
                labels[col].append(ax.text(0.0, y, text, transform=ax.transAxes,
                                           ha="left", va="center",
                                           fontsize=BODY_FONTSIZE, color=BODY_INK))
                continue
            supported = text != NONE
            marks[col].append(ax.text(
                0.0, y, MARK_YES if supported else MARK_NO, transform=ax.transAxes,
                ha="left", va="center", fontsize=BODY_FONTSIZE,
                color=MARK_YES_INK if supported else MARK_NO_INK,
                fontfamily=MARK_FONT,
            ))
            if supported and text:
                for i, line in enumerate(text.split("\n")):
                    labels[col].append(ax.text(
                        0.0, y - row_h * i, line, transform=ax.transAxes,
                        ha="left", va="center", fontsize=BODY_FONTSIZE,
                        color=BODY_INK))
        cursor -= row_h * lines

    rules = [(header_y + row_h * 0.65, 1.1, RULE_INK),
             (header_y - row_h * 0.5, 0.8, RULE_INK),
             (cursor, 1.1, RULE_INK)]
    rules += [(y, GROUP_RULE_WIDTH, RULE_INK) for y in separators]
    notes = []
    note_y = cursor - row_h * 0.85
    for note in FOOTNOTES:
        notes.append(ax.text(0.0, note_y, note, transform=ax.transAxes, ha="left",
                             va="top", fontsize=FOOTNOTE_FONTSIZE, color="#555555"))
        note_y -= row_h * FOOTNOTE_SPACING
    return {"headers": headers, "marks": marks, "labels": labels, "rules": rules}


def _fit(fig: plt.Figure, ax: plt.Axes, drawn: dict) -> None:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()

    def width(a) -> float:
        bb = a.get_window_extent(r)
        return inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0]

    def block(artists) -> float:
        return max((width(a) for a in artists), default=0.0)

    headers, marks, labels = drawn["headers"], drawn["marks"], drawn["labels"]
    offsets = [block(c) + MARK_GAP if c else 0.0 for c in marks]
    widths = [max(width(h), o + block(l)) for h, o, l in zip(headers, offsets, labels)]

    gaps = [COLUMN_GAP] * (len(widths) - 1) + [0.0]
    total = sum(widths) + sum(gaps)
    scale = min(1.0 / total, 1.0)
    print(f"  content width = {total:.3f} of the text block")
    # The rules span the full text block, so the columns are spread to match
    # rather than huddling on the left half of it.
    if total < 1.0 and len(gaps) > 1:
        slack = (1.0 - total) / (len(gaps) - 1)
        gaps = [g + slack if i < len(gaps) - 1 else g for i, g in enumerate(gaps)]

    x = 0.0
    for header, col_marks, col_labels, w, gap, offset in zip(
        headers, marks, labels, widths, gaps, offsets
    ):
        header.set_x(x)
        for a in col_marks:
            a.set_x(x)
        for a in col_labels:
            a.set_x(x + offset * scale)
        x += (w + gap) * scale

    for y, lw, color in drawn["rules"]:
        ax.plot([0, 1], [y, y], transform=ax.transAxes, color=color,
                linewidth=lw, clip_on=False)


def plot(table: pd.DataFrame, output_dir: Path) -> FigurePaths:
    plt.rcParams.update(style.rcparams())
    fig = plt.figure(figsize=(style.FIGURE_WIDTH_IN, FIGURE_HEIGHT_MM / style.MM_PER_INCH),
                     dpi=style.FIGURE_DPI)
    grid = fig.add_gridspec(1, 1, left=TABLE_MARGIN_LEFT, right=TABLE_MARGIN_RIGHT,
                            top=0.97, bottom=0.05)
    ax = fig.add_subplot(grid[0])
    drawn = _draw(ax, table)
    style.apply_journal_style(fig, {}, mirror_static_ylabel=False)
    _fit(fig, ax, drawn)
    paths = style.export(fig, {"_data": table}, output_dir, FILENAME_PREFIX, EXPORT_SUBDIR)
    _write_markdown(table, paths.csv.with_name(f"{FILENAME_PREFIX}_table.md"))
    _write_latex(table, paths.csv.with_name(f"{FILENAME_PREFIX}_table.txt"))
    return paths


def _cell_text(column: str, value: str, yes: str, no: str) -> str:
    """One cell as marked-up text: the mark, then whatever the cell still says."""
    text = str(value)
    if column in UNMARKED:
        return text
    if text == NONE:
        return no
    return f"{yes} {text}".strip()


def _write_markdown(table: pd.DataFrame, path: Path) -> None:
    """A Markdown copy, for pasting into a manuscript or an issue."""
    lines = [
        "| " + " | ".join(table.columns) + " |",
        "|" + "|".join(["---"] * len(table.columns)) + "|",
    ]
    for row in table.itertuples(index=False):
        cells = [_cell_text(c, v, MARK_YES, MARK_NO) for c, v in zip(table.columns, row)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [""] + list(FOOTNOTES)
    path.write_text("\n".join(lines) + "\n")


def _write_latex(table: pd.DataFrame, path: Path) -> None:
    """A booktabs copy, ruled between the 2D and the 3D models like the figure."""
    yes = r"\textcolor{marktrue}{\checkmark}"
    no = r"\textcolor{markfalse}{$\times$}"
    dim_col = table.columns.get_loc("Dim")

    body, previous_dim = [], None
    for row in table.itertuples(index=False):
        if previous_dim is not None and row[dim_col] != previous_dim:
            body.append(r"\midrule")
        previous_dim = row[dim_col]
        cells = [_cell_text(c, v, yes, no) for c, v in zip(table.columns, row)]
        body.append(" & ".join(cells) + r" \\")

    head = " & ".join(rf"\textbf{{{c}}}" for c in table.columns) + r" \\"
    notes = " ".join(n.lstrip("* ") for n in FOOTNOTES)
    lines = [
        "% Requires \\usepackage{booktabs}, \\usepackage{amssymb}, \\usepackage{xcolor}",
        r"\definecolor{marktrue}{HTML}{" + MARK_YES_INK.lstrip("#") + "}",
        r"\definecolor{markfalse}{HTML}{" + MARK_NO_INK.lstrip("#") + "}",
        r"\begin{table}[t]",
        r"  \centering\small",
        r"  \begin{tabular}{" + "l" * len(table.columns) + "}",
        r"    \toprule",
        "    " + head,
        r"    \midrule",
        *(f"    {line}" for line in body),
        r"    \bottomrule",
        r"  \end{tabular}",
        r"  \caption{Prompt support of the benchmarked models."
        + (f" {notes}" if notes else "")
        + "}",
        r"  \label{tab:sup-prompt-support}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def create(input_dir: Path, output_dir: Path) -> FigurePaths:
    """``input_dir`` is unused - the table describes the models, not the results."""
    return plot(build_table(), output_dir)
