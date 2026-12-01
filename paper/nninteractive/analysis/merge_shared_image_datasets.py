"""Merge benchmark datasets that share their images into one dataset.

HCC-TACE-Seg liver (Dataset137) and tumours (Dataset139) are the same 65 scans with different targets. In every
cross-dataset aggregate they count as ONE dataset, scored with interbench's rule (evaluate._case_means): Dice and
predict_time_s averaged over the objects of each image ("case"), then over the images. No class balancing.

interbench pool aggregates per-dataset means, so the merge starts from the per-object results (a table written by
`interbench objects`). This script:
  1. reads a pool output folder (summary.csv, dice_summary*.csv, time_summary*.csv; read-only),
  2. reads the per-object results of the datasets to merge from the objects table,
  3. checks that each source dataset recomputed from its objects reproduces the pooled per-dataset value
     (to 4 decimals, the rounding of the pooled tables); aborts otherwise,
  4. writes the same seven CSVs to --out, with the first dataset of each group replaced by the merged values and the
     other datasets of the group removed; the cross-dataset means/dense files are re-pooled as interbench pool does.

Re-pooling uses the per-dataset values of the other datasets as pooled (rounded to 4 decimals), so pooled values
can differ from a pooling of unrounded results by up to 0.00005 Dice (0.005 percentage points).

Usage:
  python merge_shared_image_datasets.py --summaries <pool output dir> --objects <objects table> \
      --out <dir> [--group Dataset137+Dataset139]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ITER_COLS = [f"iter_{i}" for i in range(11)]
CASE_COLS = ["dice", "predict_time_s", "n_x", "n_y", "n_z"]


def case_means(objects: pd.DataFrame) -> dict[str, float | int]:
    """interbench evaluate._case_means: object mean per case, then mean over cases."""
    per_case = objects.groupby("case", sort=False)[CASE_COLS].mean()
    return {
        "n_cases": len(per_case),
        "mean_dice": per_case["dice"].mean(),
        "mean_time": per_case["predict_time_s"].mean(),
        "mean_n_x": per_case["n_x"].mean(),
        "mean_n_y": per_case["n_y"].mean(),
        "mean_n_z": per_case["n_z"].mean(),
        "n_objects": len(objects),
        "mean_obj_dice": objects["dice"].mean(),
        "mean_obj_time": objects["predict_time_s"].mean(),
        "mean_obj_n_x": objects["n_x"].mean(),
        "mean_obj_n_y": objects["n_y"].mean(),
        "mean_obj_n_z": objects["n_z"].mean(),
    }


_TABLES: dict[Path, pd.DataFrame] = {}


def load_objects(table: Path, model: str, dataset: str, strategy: str, seed: int, it: str | None) -> pd.DataFrame:
    """Per-object results of one setting from the objects table, in the order of their results.json."""
    if table not in _TABLES:
        _TABLES[table] = pd.read_csv(table, float_precision="round_trip")
    df = _TABLES[table]
    sel = (df.model == model) & (df.dataset == int(dataset.removeprefix("Dataset"))) & (df.strategy == strategy) \
        & (df.seed == int(seed))
    sel &= df["iter"].isna() if it is None else (df["iter"] == int(it.removeprefix("iter_")))
    if not sel.any():
        raise FileNotFoundError(f"missing per-object results: {model} {dataset} {strategy} seed{seed} {it}")
    out = df[sel].drop(columns=["model", "dataset", "strategy", "seed", "iter"]).reset_index(drop=True)
    out["dataset"] = dataset
    return out


def merged_and_check(cache, model, group, strategy, seed, it, collected: dict[str, float],
                     collected_time: dict[str, float] | None = None) -> dict:
    """Merged case means for one setting; verifies each source dataset against its collected Dice (and time)."""
    parts = []
    for ds in group:
        df = load_objects(cache, model, ds, strategy, seed, it)
        own = case_means(df)
        for key, ref_map in [("mean_dice", collected), ("mean_time", collected_time)]:
            if ref_map is None:
                continue
            ref = ref_map.get(ds)
            if ref is None or pd.isna(ref) or abs(round(own[key], 4) - ref) > 1.5e-4:
                raise ValueError(f"{model} {ds} {strategy} {it}: recomputed {key} {own[key]:.4f} != collected {ref}")
        parts.append(df)
    return case_means(pd.concat(parts, ignore_index=True))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summaries", type=Path, required=True)
    ap.add_argument("--objects", type=Path, required=True, help="objects table (interbench objects)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group", action="append", default=None,
                    help="datasets sharing images, joined by '+'; the first keeps its ID (default Dataset137+Dataset139)")
    args = ap.parse_args()
    groups = [g.split("+") for g in (args.group or ["Dataset137+Dataset139"])]
    src, out, cache = args.summaries, args.out, args.objects
    out.mkdir(parents=True, exist_ok=True)
    report = []

    # ---- static (single-prompt) results: summary.csv records -> dice/time pivots
    try:
        summary = pd.read_csv(src / "summary.csv", float_precision="round_trip")
    except pd.errors.EmptyDataError:
        summary = pd.DataFrame()
    if not summary.empty:
        for group in groups:
            keep, drop = group[0], group[1:]
            rows = []
            for (model, strategy, seed), g in summary[summary.dataset.isin(group)].groupby(["model", "strategy", "seed"]):
                collected = dict(zip(g.dataset, g.mean_dice.round(4)))
                if set(collected) != set(group):
                    raise ValueError(f"{model} {strategy}: static results not present for all of {group}")
                rec = merged_and_check(cache, model, group, strategy, seed, None, collected,
                                       dict(zip(g.dataset, g.mean_time.round(4))))
                rows.append({"model": model, "dataset": keep, "strategy": strategy, **rec, "seed": seed})
                report.append((model, strategy, "static", collected, rec["mean_dice"]))
            summary = summary[~summary.dataset.isin(group)]
            summary = pd.concat([summary, pd.DataFrame(rows)[summary.columns]], ignore_index=True)
        summary.to_csv(out / "summary.csv", index=False)
        for value, name in [("mean_dice", "dice_summary.csv"), ("mean_time", "time_summary.csv")]:
            piv = summary.pivot_table(index=["model", "strategy", "seed"], columns="dataset", values=value).reset_index()
            piv.columns.name = None
            dcols = [c for c in piv.columns if c.startswith("Dataset")]
            piv["mean"] = piv[dcols].mean(axis=1, skipna=True)
            piv.round(4).to_csv(out / name, index=False)
    else:
        for name in ["summary.csv", "dice_summary.csv", "time_summary.csv"]:
            (out / name).write_text((src / name).read_text())

    # ---- interactive results: per-dataset wide tables
    dice_w = pd.read_csv(src / "dice_summary_interactive.csv", float_precision="round_trip")
    time_w = pd.read_csv(src / "time_summary_interactive.csv", float_precision="round_trip")
    for group in groups:
        keep = group[0]
        new_dice, new_time = [], []
        sel = dice_w[dice_w.dataset.isin(group)]
        for (model, strategy, seed), g in sel.groupby(["model", "strategy", "seed"]):
            if set(g.dataset) != set(group):
                raise ValueError(f"{model} {strategy}: interactive results not present for all of {group}")
            d_row = {"model": model, "dataset": keep, "strategy": strategy, "seed": seed}
            t_row = dict(d_row)
            tg = time_w[(time_w.model == model) & (time_w.strategy == strategy) & (time_w.seed == seed)
                        & time_w.dataset.isin(group)]
            for it in ITER_COLS:
                collected = dict(zip(g.dataset, g[it]))
                collected_time = dict(zip(tg.dataset, tg[it]))
                if all(pd.isna(v) for v in collected.values()):
                    d_row[it] = t_row[it] = np.nan
                    continue
                rec = merged_and_check(cache, model, group, strategy, seed, it, collected, collected_time)
                d_row[it], t_row[it] = rec["mean_dice"], rec["mean_time"]
                d_row["n_cases"] = t_row["n_cases"] = rec["n_cases"]
            d_row["auc"] = np.mean([d_row[c] for c in ITER_COLS])  # from the unrounded curve, as collect_results
            report.append((model, strategy, "auc", dict(zip(g.dataset, g["auc"])), d_row["auc"]))
            new_dice.append(d_row)
            new_time.append(t_row)
        dice_w = pd.concat([dice_w[~dice_w.dataset.isin(group)], pd.DataFrame(new_dice)[dice_w.columns]], ignore_index=True)
        time_w = pd.concat([time_w[~time_w.dataset.isin(group)], pd.DataFrame(new_time)[time_w.columns]], ignore_index=True)

    order = ["model", "strategy", "seed", "dataset"]
    dice_w = dice_w.sort_values(order).reset_index(drop=True)
    time_w = time_w.sort_values(order).reset_index(drop=True)

    def dense(wide: pd.DataFrame, with_auc: bool) -> pd.DataFrame:
        keys = ["model", "strategy", "seed"]
        g = wide.groupby(keys, as_index=False)
        res = g[ITER_COLS].mean().merge(g["dataset"].nunique().rename(columns={"dataset": "n_datasets"}), on=keys)
        res = res[keys + ["n_datasets"] + ITER_COLS]
        if with_auc:
            res["auc"] = res[ITER_COLS].mean(axis=1, skipna=False)
        return res.round(4)

    dense(dice_w, True).to_csv(out / "dice_summary_interactive_dense.csv", index=False)
    dense(time_w, False).to_csv(out / "time_summary_interactive_dense.csv", index=False)
    dice_w.round(4).to_csv(out / "dice_summary_interactive.csv", index=False)
    time_w.round(4).to_csv(out / "time_summary_interactive.csv", index=False)

    rep = pd.DataFrame(report, columns=["model", "strategy", "kind", "collected", "merged"])
    rep.to_csv(out / "merge_report.csv", index=False)
    print(f"merged {len(rep)} settings for groups {groups}; all source datasets reproduced their collected values")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
