"""Supplementary Table 4: refinement curves summarised by initial Dice, final Dice (after ten corrections) and AUC.

Dice in percent, per-case means per dataset, averaged over the 31 evaluation datasets (137 + 139 merged); AUC is the
mean Dice over the eleven rounds. Top: the point refinement of every method (Fig. 3c), µSAM2 also with its organelle
model on the two mitochondria datasets (399, 410; per-dataset values of the µSAM2 comparison, same objects and
prompts). Bottom: nnInteractive by prompt type (Fig. 3d).

    python analysis/refinement_auc_table.py [MERGED_DIR] [ANALYSIS_DIR] [OUT_DIR]
    (defaults: output/merged, output/analysis, output/; writes refinement_auc_table.csv and .tex rows)
"""

import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

PAPER_DIR = Path(__file__).resolve().parents[1]
MERGED = Path(sys.argv[1]) if len(sys.argv) > 1 else PAPER_DIR / "output" / "merged"
ANALYSIS = Path(sys.argv[2]) if len(sys.argv) > 2 else PAPER_DIR / "output" / "analysis"
OUT = Path(sys.argv[3]) if len(sys.argv) > 3 else PAPER_DIR / "output"
IT = [f"iter_{i}" for i in range(11)]
AX = "point__interactive__3d__axial__axial_error__10steps"
SLICE = "point__interactive__2d_slice_wise__axial__axial_error__10steps"
ALL_AXES = "__interactive__3d_single_slice__all_axes__all_axes_error__10steps"

POINT_ROWS = [  # (label, model, strategy), in the order of the table
    ("nnInteractive", "nninteractive", AX),
    ("ScribblePrompt (slice-wise)", "scribbleprompt", SLICE),
    ("SAM3 (slice-wise)", "sam3", SLICE),
    ("SAM (slice-wise)", "sam", SLICE),
    ("SAM2 (slice-wise)", "sam2", SLICE),
    ("SAM-Med2D (slice-wise)", "sammed2d", SLICE),
    ("SAM-Med3D", "sammed3d", AX),
    ("MedSAM2", "medsam2", AX),
    ("VISTA3D", "vista3d", AX),
    ("µSAM2 (hvit_t_cells)", "usam2_t", AX),
    ("µSAM2, organelle model on mitochondria", "usam2_t+em_mito", AX),
    ("µSAM2 (hvit_l_cells)", "usam2_l", AX),
    ("SegVol (positive corrections only)", "segvol", "point__interactive__3d__axial__axial_fn_error__10steps"),
    ("SAM2 (video mode)", "sam2video", AX),
]
TYPE_ROWS = [
    ("Point", AX),
    ("2D bounding box", "box" + ALL_AXES),
    ("Scribble", "scribble" + ALL_AXES),
    ("Lasso", "lasso" + ALL_AXES),
    ("Lasso, then scribbles", "lasso_then_scribble" + ALL_AXES),
    ("Random prompt type per step", "random__interactive__3d_single_slice__random__3d_error__10steps"),
]


def pct(x: float) -> str:
    """Dice fraction -> percent with one decimal, ties rounded up (the source values have four decimals)."""
    return str((Decimal(repr(float(x))) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def curve(dense: pd.DataFrame, model: str, strategy: str) -> pd.Series:
    row = dense[(dense.model == model) & (dense.strategy == strategy)]
    assert len(row) == 1, (model, strategy, len(row))
    return row.iloc[0][IT].astype(float)


def organelle_curve() -> pd.Series:
    """usam2_t's per-dataset curves with 399 and 410 from the mitochondria model, averaged over the datasets."""
    wide = pd.read_csv(MERGED / "main" / "dice_summary_interactive.csv")
    t = wide[(wide.model == "usam2_t") & (wide.strategy == AX)].set_index("dataset")[IT].astype(float)
    micro = pd.read_csv(ANALYSIS / "micro21_per_dataset_percase.tsv", sep="\t")
    for d in (399, 410):
        m = micro[(micro.model == "usam2_s_em_mito") & (micro.prompt == "point") & (micro.dataset == d)]
        assert len(m) == 1, d
        t.loc[f"Dataset{d}"] = m.iloc[0][[f"s{i}" for i in range(11)]].astype(float).values
    assert len(t) == 31, len(t)
    return t.mean()


def main() -> None:
    dense = pd.read_csv(MERGED / "main" / "dice_summary_interactive_dense.csv")
    types = pd.read_csv(MERGED / "iteration_types" / "dice_summary_interactive_dense.csv")
    rows = []
    for label, model, strategy in POINT_ROWS:
        c = organelle_curve() if model == "usam2_t+em_mito" else curve(dense, model, strategy)
        rows.append(("point refinement (Fig. 3c)", label, c))
    for label, strategy in TYPE_ROWS:
        c = curve(dense if strategy == AX else types, "nninteractive", strategy)
        rows.append(("nnInteractive by prompt type (Fig. 3d)", label, c))
    table = pd.DataFrame([{"section": s, "row": label, "initial": 100 * c["iter_0"], "final": 100 * c["iter_10"],
                           "auc": 100 * c.mean()} for s, label, c in rows])
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "refinement_auc_table.csv", index=False, float_format="%.4f")
    lines = [f"{label} & {pct(c['iter_0'])} & {pct(c['iter_10'])} & {pct(c.mean())} \\\\" for _, label, c in rows]
    (OUT / "refinement_auc_table.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
