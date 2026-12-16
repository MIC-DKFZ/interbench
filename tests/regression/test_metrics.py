"""Mask shape validation and NSD in mm and voxels (CPU, seconds)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from interbench.config import BenchmarkConfig, DatasetConfig
from interbench.evaluation.metrics import dice_score, normalized_surface_distance

import test_pipeline  # noqa: F401  (registers the dummy models)
from phantom import DATASET_ID


@pytest.mark.parametrize("foreground", [True, False])
@pytest.mark.parametrize("metric, kwargs", [(dice_score, {}), (normalized_surface_distance, {"spacing": None})])
def test_metrics_reject_broadcastable_masks(foreground, metric, kwargs):
    # Broadcasting the single slice over three slices would give Dice 1.5 for full masks.
    pred = np.full((1, 4, 4), foreground)
    gt = np.full((3, 4, 4), foreground)
    with pytest.raises(ValueError, match="Prediction shape"):
        metric(pred, gt, **kwargs)


def test_nsd_mm_and_voxels():
    gt = np.zeros((12, 12, 12), dtype=bool)
    gt[3:8, 3:9, 3:9] = True
    pred = np.roll(gt, 1, axis=0)  # shifted by one voxel along the first axis
    spacing = np.array([2.0, 1.0, 1.0])  # that voxel is 2 mm: within 1 voxel, not within 1 mm
    assert normalized_surface_distance(pred, gt, None, tolerance=1.0) == 1.0
    assert normalized_surface_distance(pred, gt, spacing, tolerance=1.0) < 1.0
    assert normalized_surface_distance(pred, gt, spacing, tolerance=2.0) == 1.0
    assert normalized_surface_distance(pred, gt, np.ones(3), 1.0) == normalized_surface_distance(pred, gt, None, 1.0)
    empty = np.zeros_like(gt)
    assert np.isnan(normalized_surface_distance(empty, empty, None))
    assert normalized_surface_distance(empty, gt, None) == 0.0


def test_evaluate_nsd_units(tmp_path, monkeypatch):
    """`evaluate` with compute_nsd: per object the NSD of the prediction, in mm or in voxels as configured."""
    import interbench.runner
    from interbench.evaluation.evaluate import _parse_label_id, evaluate_all
    from interbench.io.datasets import binarize_gt
    from interbench.io.loading import load_labels_native
    from interbench.runner import run_benchmark

    monkeypatch.setattr(interbench.runner, "SETTLE_BEFORE_TIMING_S", 0.0)
    results = tmp_path / "results"
    base = dict(seeds=[42], models=["regression_dummy_3d"], datasets=[DatasetConfig(identifier=DATASET_ID)],
                prompt_strategies=["box__static__3d__3d"])
    run_benchmark(BenchmarkConfig(**base), results_root=results, export_workers=1)

    nsd = {}
    for unit in ("mm", "voxels"):
        cfg = BenchmarkConfig(**base, overwrite=True, compute_nsd=True, nsd_tolerance=1.0, nsd_tolerance_unit=unit)
        evaluate_all(results, n_workers=1, cfg=cfg)
        (results_json,) = results.rglob("results.json")
        got = {(c["case"], str(c["label_id"])): c["nsd"] for c in json.loads(results_json.read_text())["cases"]}
        expected = {}
        for pred_path in sorted(results_json.parent.glob("*_pred.nii.gz")):
            meta = json.loads(pred_path.with_name(pred_path.name.replace("_pred.nii.gz", "_meta.json")).read_text())
            label_id = _parse_label_id(meta["label_id"])
            gt, _, spacing = load_labels_native(meta["gt_path"])
            pred, _, _ = load_labels_native(str(pred_path))
            expected[(meta["case"], str(label_id))] = normalized_surface_distance(
                pred, binarize_gt(gt, label_id), spacing if unit == "mm" else None, tolerance=1.0
            )
        assert got == expected and len(got) > 1
        nsd[unit] = got
    # phantom spacing (2.5, 0.8, 0.8) mm: within 1 mm implies within 1 voxel, but not the other way round
    assert all(nsd["voxels"][k] >= nsd["mm"][k] for k in nsd["mm"])
    assert nsd["voxels"] != nsd["mm"]
