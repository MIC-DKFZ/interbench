"""Per-object results of a results root as one table.

``interbench evaluate`` writes a ``results.json`` with one entry per object into every evaluated setting folder
(``<model>/<DatasetXXX>/<strategy>/seed<k>/[iter_<i>/]``). This module collects them into one row per object,
iteration and setting, for analyses that need more than the per-dataset means of ``interbench pool``:

    interbench objects --results-dir RESULTS --out objects.csv.gz [--datasets 137 139] [--models nninteractive]
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

_DATASET_RE = re.compile(r"^Dataset(\d+)$")
_SEED_RE = re.compile(r"^seed(\d+)$")
_ITER_RE = re.compile(r"^iter[_-]?(\d+)$")
COLUMNS = ["model", "dataset", "strategy", "seed", "iter", "case", "label_id", "label_name", "dice", "n_x", "n_y",
           "n_z", "set_image_time_s", "predict_time_s"]


def _subdirs(path: Path) -> list[Path]:
    with os.scandir(path) as it:
        return sorted(Path(e.path) for e in it if e.is_dir())


def iter_result_files(
    results_root: Path, datasets: set[int] | None = None, models: set[str] | None = None
) -> Iterator[tuple[Path, str, int, str, int, int | None]]:
    """Yield (results.json, model, dataset id, strategy, seed, iteration or None for static settings)."""
    for model_dir in _subdirs(results_root):
        if models is not None and model_dir.name not in models:
            continue
        for dataset_dir in _subdirs(model_dir):
            m = _DATASET_RE.match(dataset_dir.name)
            if not m or (datasets is not None and int(m.group(1)) not in datasets):
                continue
            for strategy_dir in _subdirs(dataset_dir):
                for seed_dir in _subdirs(strategy_dir):
                    s = _SEED_RE.match(seed_dir.name)
                    if not s:
                        continue
                    iter_dirs = [(d, _ITER_RE.match(d.name)) for d in _subdirs(seed_dir)]
                    iter_dirs = [(d, int(i.group(1))) for d, i in iter_dirs if i]
                    targets = iter_dirs if iter_dirs else [(seed_dir, None)]
                    for directory, it in sorted(targets, key=lambda x: -1 if x[1] is None else x[1]):
                        if (directory / "results.json").is_file():
                            yield (directory / "results.json", model_dir.name, int(m.group(1)), strategy_dir.name,
                                   int(s.group(1)), it)


def collect_objects(
    results_root: Path, datasets: set[int] | None = None, models: set[str] | None = None
) -> pd.DataFrame:
    rows = []
    for path, model, dataset, strategy, seed, it in iter_result_files(Path(results_root), datasets, models):
        with open(path) as f:
            cases = json.load(f)["cases"]
        for case in cases:
            label = case["label_id"]
            rows.append({**case, "label_id": ",".join(map(str, label)) if isinstance(label, list) else label,
                         "model": model, "dataset": dataset, "strategy": strategy, "seed": seed, "iter": it})
    df = pd.DataFrame(rows)
    for column in COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    extra = [c for c in df.columns if c not in COLUMNS]
    df = df[COLUMNS + extra]
    df["iter"] = df["iter"].astype("Int64")
    # settings in a fixed order; objects in the order of their results.json (keeps float sums reproducible)
    return df.sort_values(["model", "dataset", "strategy", "seed", "iter"], kind="stable",
                          na_position="first").reset_index(drop=True)


def export_objects(results_root: Path, out: Path, datasets=None, models=None) -> pd.DataFrame:
    df = collect_objects(results_root, set(datasets) if datasets else None, set(models) if models else None)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    compression = {"method": "gzip", "mtime": 0} if out.suffix == ".gz" else None
    df.to_csv(out, index=False, sep="\t" if ".tsv" in out.name else ",", compression=compression)
    return df
