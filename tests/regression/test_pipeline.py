"""run -> evaluate -> pool with deterministic dummy models (CPU, seconds).

The dummy models turn prompts into masks by a fixed rule, so the whole pipeline (runner loop, early stop and padding,
prediction export to the original orientation, evaluation, pooling) can be checked without a GPU or checkpoints.
"""

from __future__ import annotations

import hashlib
import json

import nibabel as nib
import numpy as np
import pandas as pd

from interbench.config import BenchmarkConfig, DatasetConfig
from interbench.models.base import InteractiveModel
from interbench.models.registry import MODEL_REGISTRY, register_model

from conftest import check_reference
from phantom import DATASET_ID

STRATEGIES_3D = [
    "point__static__3d__3d",
    "box__static__3d__3d",
    "box__static__3d_single_slice__axial",
    "point__interactive__3d__axial__axial_error__10steps",
    "point__interactive__3d__3d__3d_fn_error__10steps",
    "box__interactive__3d_single_slice__all_axes__all_axes_error__10steps",
    "box_point__interactive__3d_single_slice__axial__axial_error__10steps",
    "lasso__interactive__3d_single_slice__all_axes__all_axes_error__10steps",
    "scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps",
    "lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps",
    "lasso_point__interactive__3d_single_slice__axial__axial_error__10steps",
    "random__interactive__3d_single_slice__random__3d_error__10steps",
]
STRATEGIES_2D = [
    "box__static__2d_per_slice__3d__interpolation_1parts",
    "point__interactive__2d_slice_wise__axial__axial_error__10steps",
    "box__interactive__2d_slice_wise__axial__axial_error__10steps",
]


class _Dummy(InteractiveModel):
    """Paints balls around clicks, fills boxes and copies lasso / scribble crops; negatives erase."""

    supported_prompt_types = {"points", "boxes", "lasso", "scribble"}

    def _load_model(self) -> None:
        self.device = "cpu"  # no GPU needed
        self.shape = None

    def set_image(self, image, spacing, *, affine=None, image_path=None) -> None:
        self.shape = image.shape

    def predict(self, prompt):
        pred = np.zeros(self.shape, dtype=np.uint8)
        d, h, w = np.indices(self.shape)
        for positive in (1, 0):
            if prompt.has_boxes:
                for box, label in zip(prompt.boxes, prompt.box_labels):
                    if int(label) == positive:
                        lo, hi = np.asarray(box, dtype=int)[:, 0], np.asarray(box, dtype=int)[:, 1]
                        pred[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = positive
            if prompt.has_image_prompts:
                for ip, label in zip(prompt.image_prompts, prompt.image_prompt_labels):
                    if int(label) == positive:
                        (i0, i1), (j0, j1), (k0, k1) = ip.bbox
                        region = pred[i0:i1, j0:j1, k0:k1]
                        region[np.asarray(ip.image) > 0] = positive
            if prompt.has_points:
                for (pi, pj, pk), label in zip(prompt.points, prompt.point_labels):
                    if int(label) == positive:
                        pred[((d - pi) / 1.0) ** 2 + ((h - pj) / 4.0) ** 2 + ((w - pk) / 4.0) ** 2 <= 1] = positive
        return pred, None


@register_model
class DummyModel3D(_Dummy):
    name = "regression_dummy_3d"
    dim = 3


@register_model
class DummyModel2D(_Dummy):
    name = "regression_dummy_2d"
    dim = 2


def _digest(arr: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(arr, dtype=np.uint8)).hexdigest()[:16]


def test_run_evaluate_pool(tmp_path, monkeypatch):
    import interbench.runner
    from interbench.evaluation.collect_results import process_results
    from interbench.evaluation.evaluate import evaluate_all
    from interbench.runner import run_benchmark

    monkeypatch.setattr(interbench.runner, "SETTLE_BEFORE_TIMING_S", 0.0)  # timing is not checked here

    assert {"regression_dummy_3d", "regression_dummy_2d"} <= set(MODEL_REGISTRY)
    results = tmp_path / "results"
    cfg = BenchmarkConfig(
        seeds=[42],
        models=["regression_dummy_3d", "regression_dummy_2d"],
        datasets=[DatasetConfig(identifier=DATASET_ID)],
        prompt_strategies=STRATEGIES_3D + STRATEGIES_2D,
    )
    run_benchmark(cfg, results_root=results, export_workers=2)
    evaluate_all(results, n_workers=2, cfg=cfg)
    process_results(results)

    out = {}
    for pred in sorted(results.rglob("*_pred.nii.gz")):
        rel = str(pred.relative_to(results))
        out[f"pred|{rel}"] = _digest(np.asanyarray(nib.load(str(pred)).dataobj))
        prompt = json.loads(pred.with_name(pred.name.replace("_pred.nii.gz", "_prompt.json")).read_text())
        out[f"prompt|{rel}"] = hashlib.md5(json.dumps(prompt, sort_keys=True).encode()).hexdigest()[:16]
    for rj in sorted(results.rglob("results.json")):
        data = json.loads(rj.read_text())
        for case in data["cases"]:
            out[f"result|{rj.relative_to(results).parent}|{case['case']}|{case['label_id']}"] = {
                k: (round(v, 10) if isinstance(v, float) else v) for k, v in case.items() if "time" not in k
            }
    for csv in sorted(results.glob("*.csv")):
        df = pd.read_csv(csv)
        if "time" in csv.name:  # measured times differ between runs: check the layout only
            out[f"csv|{csv.name}"] = {"columns": list(df.columns), "rows": len(df)}
        else:
            df = df[[c for c in df.columns if "time" not in c]]
            out[f"csv|{csv.name}"] = json.loads(df.round(10).to_json(orient="split"))
    check_reference("pipeline", out)

    from interbench.evaluation.export_objects import export_objects

    table = export_objects(results, tmp_path / "objects.csv.gz", datasets=[DATASET_ID])
    expected = sorted(round(v["dice"], 10) for k, v in out.items() if k.startswith("result|"))
    assert sorted(table["dice"].round(10)) == expected  # every evaluated object exactly once

    # pooling a selection of the settings gives the same rows as the full pool restricted to them
    sub = tmp_path / "pool_3d"
    process_results(results, output_dir=sub, include=lambda model, dataset, strategy: model == "regression_dummy_3d")
    for name in ["summary.csv", "dice_summary_interactive.csv", "dice_summary_interactive_dense.csv"]:
        full = pd.read_csv(results / name)
        part = pd.read_csv(sub / name)
        full = full[full.model == "regression_dummy_3d"].reset_index(drop=True)
        cols = [c for c in full.columns if "time" not in c]
        pd.testing.assert_frame_equal(part[cols], full[cols])

    # standard plots: every interactive and static strategy, and the AUC table equal to the pooled one
    from interbench.plotting import plot_all

    written = plot_all(results, tmp_path / "plots")
    assert all(p.exists() for p in written)
    names = {p.name for p in written}
    assert {f"refinement__{s}.png" for s in STRATEGIES_3D + STRATEGIES_2D if "interactive" in s} <= names
    auc = pd.read_csv(tmp_path / "plots" / "auc.csv")
    dense = pd.read_csv(results / "dice_summary_interactive_dense.csv")
    merged = auc.merge(dense[["model", "strategy", "seed", "auc"]], on=["model", "strategy", "seed"])
    assert len(merged) == len(dense) and (merged.auc_x == merged.auc_y).all()
