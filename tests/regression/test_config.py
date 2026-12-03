"""Config loading and the per-dataset native-grid option (CPU, instant)."""

from __future__ import annotations

import numpy as np
import pytest

from interbench.config import load_config
from interbench.runner import model_geometry


def test_load_config(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "seeds: [42]\nmodels: [nninteractive]\n"
        "datasets:\n  - identifier: 81\n    native_grid: true\n  - identifier: 96\n    excluded_labels: [0, 3]\n"
        "prompting:\n  prompt_strategies: [point__interactive__3d__axial__axial_error__10steps]\n"
    )
    cfg = load_config(cfg_path)
    assert [(d.identifier, d.native_grid, d.excluded_labels) for d in cfg.datasets] == [(81, True, [0]), (96, False, [0, 3])]


def test_nsd_tolerance(tmp_path):
    base = ("seeds: [42]\nmodels: [nninteractive]\ndatasets:\n  - identifier: 81\n"
            "prompting:\n  prompt_strategies: [box__static__3d__3d]\n")

    def load(extra):
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(base + extra)
        cfg = load_config(cfg_path)
        return cfg.compute_nsd, cfg.nsd_tolerance, cfg.nsd_tolerance_unit

    assert load("") == (False, 2.0, "mm")
    assert load("compute_nsd: true\nnsd_tolerance_mm: 1.5\n") == (True, 1.5, "mm")
    assert load("compute_nsd: true\nnsd_tolerance_voxels: 1\n") == (True, 1.0, "voxels")
    with pytest.raises(ValueError):
        load("nsd_tolerance_mm: 2\nnsd_tolerance_voxels: 1\n")


class _Resampling:
    resample_spacing = (1.5, 1.5, 1.5)


class _NotResampling:
    resample_spacing = None


def test_native_grid():
    spacing = np.array([0.2, 0.05, 0.05])
    affine = np.diag([0.2, 0.05, 0.05, 1.0])
    affine[:3, 3] = [1.0, 2.0, 3.0]
    s, a = model_geometry(_Resampling(), False, spacing, affine)
    assert s is spacing and a is affine
    s, a = model_geometry(_NotResampling(), True, spacing, affine)
    assert s is spacing and a is affine
    s, a = model_geometry(_Resampling(), True, spacing, affine)
    assert np.allclose(s, 1.5) and np.allclose(np.diag(a)[:3], 1.5) and np.allclose(a[:3, 3], [1.0, 2.0, 3.0])
