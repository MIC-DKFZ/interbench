from __future__ import annotations

import argparse
import re
from pathlib import Path
from interbench.evaluation.mappings import DATASET_NUM_OBJECTS, MODELS

_DATASET_RE = re.compile(r"^Dataset\d+$")
_SEED_RE = re.compile(r"^seed\d+$")
_ITER_RE = re.compile(r"^iter[_-]?\d+$")


def _count_outputs(folder: Path) -> tuple[int, int, int]:
    meta_f = 0
    pred_f = 0
    prom_f = 0
    for entry in folder.iterdir():
        if not entry.is_file():
            continue
        name = entry.name
        if name.endswith("_meta.json"):
            meta_f += 1
        elif name.endswith("_pred.nii.gz"):
            pred_f += 1
        elif name.endswith("_prompt.json"):
            prom_f += 1
    return meta_f, pred_f, prom_f


def _status_line(folder: Path, dataset: str) -> str:
    meta_f, pred_f, prom_f = _count_outputs(folder)
    has_results = (folder / "results.json").is_file()

    if dataset not in DATASET_NUM_OBJECTS:
        return (
            f"results.json: {'✅' if has_results else '❌'} | "
            f"meta={meta_f}, pred={pred_f}, prompt={prom_f} (dataset length unknown)"
        )

    exp_len = DATASET_NUM_OBJECTS[dataset]
    st_json = "✅" if has_results else "❌"
    st_meta = "✅" if meta_f == exp_len else "❌"
    st_pred = "✅" if pred_f == exp_len else "❌"
    st_prom = "✅" if prom_f == exp_len else "❌"
    return (
        f"results.json: {st_json} | "
        f"meta: {st_meta}({meta_f}/{exp_len}) | "
        f"pred: {st_pred}({pred_f}/{exp_len}) | "
        f"prompt: {st_prom}({prom_f}/{exp_len})"
    )


def _has_results_json(folder: Path) -> bool:
    return (folder / "results.json").is_file()


def _iter_result_dirs(seed_dir: Path) -> list[Path]:
    iter_dirs: list[Path] = []
    for entry in seed_dir.iterdir():
        if entry.is_dir() and _ITER_RE.match(entry.name):
            iter_dirs.append(entry)
    iter_dirs.sort(key=lambda p: p.name)
    return iter_dirs if iter_dirs else [seed_dir]


def check_status(root: Path, models: list[str], skip_complete: bool = False) -> None:
    for model in models:
        model_dir = root / model
        if not model_dir.exists():
            print(f"{model}: missing model directory")
            continue

        dataset_dirs: list[Path] = []
        for entry in model_dir.iterdir():
            if entry.is_dir() and _DATASET_RE.match(entry.name):
                dataset_dirs.append(entry)
        dataset_dirs.sort(key=lambda p: p.name)
        if not dataset_dirs:
            print(f"{model}: no DatasetXXX folders found")
            continue

        for dataset_dir in dataset_dirs:
            dataset = dataset_dir.name
            strategy_dirs: list[Path] = []
            for entry in dataset_dir.iterdir():
                if entry.is_dir():
                    strategy_dirs.append(entry)
            strategy_dirs.sort(key=lambda p: p.name)
            if not strategy_dirs:
                print(f"{model} - {dataset}: no strategies found")
                continue

            for strategy_dir in strategy_dirs:
                strategy = strategy_dir.name
                seed_dirs: list[Path] = []
                for entry in strategy_dir.iterdir():
                    if entry.is_dir() and _SEED_RE.match(entry.name):
                        seed_dirs.append(entry)
                seed_dirs.sort(key=lambda p: p.name)
                if not seed_dirs:
                    print(f"{model} - {dataset} - {strategy}: no seed folders found")
                    continue

                for seed_dir in seed_dirs:
                    seed = seed_dir.name
                    for result_dir in _iter_result_dirs(seed_dir):
                        if skip_complete and _has_results_json(result_dir):
                            continue
                        iter_suffix = f" - {result_dir.name}" if result_dir != seed_dir else ""
                        status = _status_line(result_dir, dataset)
                        print(f"{model} - {dataset} - {strategy} - {seed}{iter_suffix}: {status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Print completion status for interbench result directories."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="Root directory containing model result folders.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=MODELS,
        help="Optional subset of model names to check (default: all mapped models).",
    )
    parser.add_argument(
        "--skip-complete",
        action="store_true",
        help="Skip directories that already contain results.json.",
    )
    args = parser.parse_args()

    check_status(args.results_root, args.models, skip_complete=args.skip_complete)
