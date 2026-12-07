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
    compute_nsd: bool = False
    # NSD tolerance in mm (physical, from the image spacing) or in voxels (for data without a meaningful physical
    # spacing, e.g. natural images or microscopy). YAML: nsd_tolerance_mm (default 2) or nsd_tolerance_voxels.
    nsd_tolerance: float = 2.0
    nsd_tolerance_unit: str = "mm"  # "mm" or "voxels"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

_TOP_KEYS = {"seeds", "models", "datasets", "prompting", "debug", "overwrite", "compute_nsd", "nsd_tolerance_mm",
             "nsd_tolerance_voxels"}
_DATASET_KEYS = {"identifier", "excluded_labels", "native_grid"}
_PROMPTING_KEYS = {"prompt_strategies"}


def _check_keys(where: str, given, allowed: set[str]) -> None:
    if not isinstance(given, dict):
        raise ValueError(f"{where}: expected a mapping, got {type(given).__name__}")
    unknown = sorted(set(given) - allowed)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}. Allowed: {sorted(allowed)}")


def validate_names(models: list[str], strategies: list[str], where: str = "config") -> None:
    """Raise if a model or prompt strategy name is unknown, before any model is loaded."""
    from interbench.models.registry import known_model_names
    from interbench.strategies import STRATEGY_REGISTRY

    known_models = known_model_names()
    bad_models = [m for m in models if m not in known_models]
    if bad_models:
        raise ValueError(f"{where}: unknown model(s) {bad_models}. Known: {sorted(known_models)}")
    bad_strategies = [s for s in strategies if s not in STRATEGY_REGISTRY]
    if bad_strategies:
        raise ValueError(
            f"{where}: unknown prompt strategy(ies) {bad_strategies}. "
            "`python scripts/print_interaction_options.py` lists all registered strategies."
        )


def load_config(path: str | Path) -> BenchmarkConfig:
    """Read and check a benchmark config (unknown keys and names raise)."""
    with open(path) as f:
        raw = yaml.safe_load(f)

    _check_keys(str(path), raw, _TOP_KEYS)
    for key in ("seeds", "models", "datasets", "prompting"):
        if key not in raw:
            raise ValueError(f"{path}: missing required key '{key}'")
    _check_keys(f"{path}: prompting", raw["prompting"], _PROMPTING_KEYS)
    if "prompt_strategies" not in raw["prompting"]:
        raise ValueError(f"{path}: missing required key 'prompting: prompt_strategies'")

    datasets = []
    for d in raw["datasets"]:
        _check_keys(f"{path}: datasets entry {d}", d, _DATASET_KEYS)
        if "identifier" not in d:
            raise ValueError(f"{path}: datasets entry {d} has no 'identifier'")
        datasets.append(DatasetConfig(
            identifier=int(d["identifier"]),
            excluded_labels=d.get("excluded_labels", [0]),
            native_grid=bool(d.get("native_grid", False)),
        ))

    cfg = BenchmarkConfig(
        seeds=raw["seeds"],
        models=raw["models"],
        datasets=datasets,
        prompt_strategies=raw["prompting"]["prompt_strategies"],
        debug=raw.get("debug", False),
        overwrite=raw.get("overwrite", False),
        compute_nsd=raw.get("compute_nsd", False),
        **_nsd_tolerance(raw),
    )
    validate_names(cfg.models, cfg.prompt_strategies, where=str(path))
    return cfg


def _nsd_tolerance(raw: dict) -> dict:
    """NSD tolerance from the YAML keys nsd_tolerance_mm (default 2 mm) or nsd_tolerance_voxels (not both)."""
    if "nsd_tolerance_mm" in raw and "nsd_tolerance_voxels" in raw:
        raise ValueError("Set either nsd_tolerance_mm or nsd_tolerance_voxels, not both.")
    unit = "voxels" if "nsd_tolerance_voxels" in raw else "mm"
    tolerance = float(raw.get(f"nsd_tolerance_{unit}", 2.0))
    if tolerance < 0:
        raise ValueError(f"nsd_tolerance_{unit} must not be negative, got {tolerance}.")
    return {"nsd_tolerance": tolerance, "nsd_tolerance_unit": unit}
