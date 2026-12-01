"""YAML configuration loading and validation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Environment-variable based paths
# ---------------------------------------------------------------------------

def get_data_root() -> Path:
    p = os.environ.get("INTERBENCH_DATA", None)
    if p is None:
        raise EnvironmentError("Set INTERBENCH_DATA to the root folder containing nnU-Net–style datasets.")
    return Path(p)


def get_models_root() -> Path:
    p = os.environ.get("INTERBENCH_MODELS", None)
    if p is None:
        raise EnvironmentError("Set INTERBENCH_MODELS to the folder containing model checkpoints.")
    return Path(p)


def get_results_root() -> Path:
    p = os.environ.get("INTERBENCH_RESULTS", None)
    if p is None:
        raise EnvironmentError("Set INTERBENCH_RESULTS to the output results folder.")
    return Path(p)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DatasetConfig:
    identifier: int
    excluded_labels: list[int] = field(default_factory=lambda: [0])
    # Datasets whose physical scale is far from human clinical imaging (small-animal CT, microscopy, ...): models that
    # resample every volume to a fixed physical spacing (InteractiveModel.resample_spacing) get a header claiming that
    # spacing, so they run on the native voxel grid like every other model instead of a meaningless resampling.
    native_grid: bool = False


@dataclass
class BenchmarkConfig:
    seeds: list[int]
    models: list[str]
    datasets: list[DatasetConfig]
    prompt_strategies: list[str]
    debug: bool = False
    overwrite: bool = False
    n_workers: int = 4
    compute_nsd: bool = False
    nsd_tolerance_mm: float = 2.0


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> BenchmarkConfig:
    with open(path) as f:
        raw = yaml.safe_load(f)

    datasets = []
    for d in raw["datasets"]:
        datasets.append(DatasetConfig(
            identifier=d["identifier"],
            excluded_labels=d.get("excluded_labels", d.get("excluded_classes", [0])),
            native_grid=bool(d.get("native_grid", False)),
        ))

    return BenchmarkConfig(
        seeds=raw["seeds"],
        models=raw["models"],
        datasets=datasets,
        prompt_strategies=raw["prompting"]["prompt_strategies"],
        debug=raw.get("debug", False),
        overwrite=raw.get("overwrite", False),
        n_workers=raw.get("n_workers", 4),
        compute_nsd=raw.get("compute_nsd", False),
        nsd_tolerance_mm=raw.get("nsd_tolerance_mm", 2.0),
    )
