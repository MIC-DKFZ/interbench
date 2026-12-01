"""Standard plots of a benchmark, from the summaries of ``interbench pool``.

    interbench plot --summaries SUMMARY_DIR --out PLOT_DIR

For every interactive strategy: the refinement curve of each model (mean Dice over datasets per step) and Dice
against cumulative inference time; for every static strategy: the mean Dice of each model; plus ``auc.csv`` (area
under the refinement curve per model and strategy). Each figure is written as PNG with the CSV it was drawn from.
The paper's own figures are in ``paper/nninteractive/figures``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Eight categorical hues in a fixed order (colour-blind checked); with more models the line style changes too, so no
# colour is ever generated. A model keeps its colour in every figure: models are ordered by name.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
DASHES = ["-", "--", ":", "-."]
TEXT, GRID = "#333333", "#e3e3e3"


def _style(models: list[str]) -> dict[str, dict]:
    return {m: {"color": PALETTE[i % len(PALETTE)], "linestyle": DASHES[(i // len(PALETTE)) % len(DASHES)]}
            for i, m in enumerate(sorted(models))}


def _axes(ax, xlabel: str, ylabel: str) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT)
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)


def _iter_cols(df: pd.DataFrame) -> list[str]:
    return sorted((c for c in df.columns if c.startswith("iter_")), key=lambda c: int(c.split("_")[1]))


def _save(fig, out: Path, name: str, table: pd.DataFrame) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    table.to_csv(out / f"{name}.csv", index=False)


def refinement_curves(summaries: Path, out: Path, style: dict | None = None) -> list[Path]:
    dice = pd.read_csv(summaries / "dice_summary_interactive_dense.csv")
    if dice.empty:
        return []
    style = style or _style(dice.model.unique().tolist())
    written = []
    for strategy, g in dice.groupby("strategy"):
        cols = _iter_cols(g)
        steps = [int(c.split("_")[1]) for c in cols]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for row in g.sort_values("auc", ascending=False).itertuples():
            ax.plot(steps, [100 * getattr(row, c) for c in cols], linewidth=2, marker="o", markersize=4,
                    label=f"{row.model} (AUC {100 * row.auc:.1f})", **style[row.model])
        _axes(ax, "Refinement step", "Mean Dice (%)")
        ax.set_title(strategy, fontsize=9, color=TEXT)
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
        name = f"refinement__{strategy}"
        _save(fig, out, name, g)
        written.append(out / f"{name}.png")
    return written


def dice_vs_time(summaries: Path, out: Path, style: dict | None = None) -> list[Path]:
    dice = pd.read_csv(summaries / "dice_summary_interactive_dense.csv")
    time = pd.read_csv(summaries / "time_summary_interactive_dense.csv")
    if dice.empty or time.empty:
        return []
    style = style or _style(dice.model.unique().tolist())
    written = []
    for strategy, g in dice.groupby("strategy"):
        cols = _iter_cols(g)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        rows = []
        for row in g.itertuples():
            t = time[(time.model == row.model) & (time.strategy == strategy) & (time.seed == row.seed)]
            if t.empty:
                continue
            seconds = np.cumsum([float(t.iloc[0][c]) for c in cols])
            values = [100 * getattr(row, c) for c in cols]
            ax.plot(seconds, values, linewidth=2, marker="o", markersize=4, label=row.model, **style[row.model])
            rows += [{"model": row.model, "step": i, "cumulative_time_s": s, "dice": v}
                     for i, (s, v) in enumerate(zip(seconds, values))]
        if not rows:
            plt.close(fig)
            continue
        ax.set_xscale("log")
        _axes(ax, "Cumulative inference time per object (s)", "Mean Dice (%)")
        ax.set_title(strategy, fontsize=9, color=TEXT)
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
        name = f"dice_vs_time__{strategy}"
        _save(fig, out, name, pd.DataFrame(rows))
        written.append(out / f"{name}.png")
    return written


def static_results(summaries: Path, out: Path, style: dict | None = None) -> list[Path]:
    dice = pd.read_csv(summaries / "dice_summary.csv")
    if dice.empty or "mean" not in dice.columns:
        return []
    style = style or _style(dice.model.unique().tolist())
    written = []
    for strategy, g in dice.groupby("strategy"):
        g = g.sort_values("mean")
        fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(g) + 1.2))
        ax.barh(g.model, 100 * g["mean"], color=[style[m]["color"] for m in g.model], height=0.6)
        for y, v in enumerate(100 * g["mean"]):
            ax.text(v + 0.5, y, f"{v:.1f}", va="center", fontsize=8, color=TEXT)
        _axes(ax, "Mean Dice (%)", "")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 105)
        ax.set_title(strategy, fontsize=9, color=TEXT)
        name = f"static__{strategy}"
        _save(fig, out, name, g)
        written.append(out / f"{name}.png")
    return written


def auc_table(summaries: Path, out: Path) -> Path:
    dice = pd.read_csv(summaries / "dice_summary_interactive_dense.csv")
    cols = _iter_cols(dice)
    table = dice[["model", "strategy", "seed", "n_datasets"]].copy()
    table["initial"] = dice[cols[0]] if cols else np.nan
    table["final"] = dice[cols[-1]] if cols else np.nan
    table["auc"] = dice["auc"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "auc.csv"
    table.sort_values(["strategy", "auc"], ascending=[True, False]).to_csv(path, index=False)
    return path


def plot_all(summaries: Path, out: Path) -> list[Path]:
    summaries, out = Path(summaries), Path(out)
    models = set()
    for name in ("dice_summary_interactive_dense.csv", "dice_summary.csv"):
        frame = pd.read_csv(summaries / name)
        if "model" in frame.columns:
            models |= set(frame.model.dropna())
    style = _style(sorted(models))  # one colour per model across all figures
    return (refinement_curves(summaries, out, style) + dice_vs_time(summaries, out, style)
            + static_results(summaries, out, style) + [auc_table(summaries, out)])
