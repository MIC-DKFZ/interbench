"""Every model wrapper on the phantom (GPU, minutes): predictions must match the stored reference.

Each model runs in its own process with 3 correction steps on two objects (organ, lesion). µSAM2 also runs on a
phantom with slices larger than 768 px, which it segments in tiles (``test_usam2_tiled``).
``INTERBENCH_REGRESSION_GPU=quick`` (default) runs each model with its main paper strategy; ``full`` runs every
strategy the paper uses for it. Models whose checkpoint is missing below ``INTERBENCH_MODELS`` are skipped.

When recording, every model runs twice. A model whose two runs give identical predictions is checked bit for bit;
one that does not is checked with a tolerance on Dice and foreground size (``exact: false`` in its reference).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from conftest import RECORD, check_reference
from phantom import CASE, DATASET_ID, DATASET_NAME, LARGE_CASE, LARGE_DATASET_ID, LARGE_DATASET_NAME, write_large_dataset

MODE = os.environ.get("INTERBENCH_REGRESSION_GPU", "quick")
STEPS = 3
DICE_TOLERANCE = 0.01
SIZE_TOLERANCE = 0.02

P2D = "point__interactive__2d_slice_wise__axial__axial_error__10steps"
P3D = "point__interactive__3d__axial__axial_error__10steps"
PAIR = "point_pair__interactive__3d__axial__axial_error__5steps"
BOX_INTERP = "box__static__2d_per_slice__3d__interpolation_1parts"
POINT_SCHEMES = [
    "point__interactive__3d__3d__3d_error__10steps",
    "point__interactive__3d__all_axes__3d_error__10steps",
    "point__interactive__3d__all_axes__all_axes_error__10steps",
    P3D,
]
NNI_TYPES = [
    "box__interactive__3d_single_slice__all_axes__all_axes_error__10steps",
    "box__static__3d_single_slice__all_axes",
    "box__static__3d_single_slice__axial",
    "box_point__interactive__3d_single_slice__axial__axial_error__10steps",
    "lasso__interactive__3d_single_slice__all_axes__all_axes_error__10steps",
    "lasso_point__interactive__3d_single_slice__axial__axial_error__10steps",
    "lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps",
    "random__interactive__3d_single_slice__random__3d_error__10steps",
    "scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps",
]
USAM2_TYPES = [
    "box__static__3d_single_slice__axial",
    "box_point__interactive__3d_single_slice__axial__axial_error__10steps",
]
# model -> (main strategy, every strategy the paper uses for it)
MODELS = {
    "sam": (P2D, [BOX_INTERP, P2D]),
    "sam2": (P2D, [BOX_INTERP, P2D]),
    "sam3": (P2D, [BOX_INTERP, P2D]),
    "sammed2d": (P2D, [BOX_INTERP, P2D]),
    "scribbleprompt": (P2D, [BOX_INTERP, P2D]),
    "medsam": (BOX_INTERP, [BOX_INTERP]),
    "sam2video": (P3D, ["box__static__3d_single_slice__axial"] + POINT_SCHEMES),
    "medsam2": (P3D, ["box__static__3d_single_slice__axial"] + POINT_SCHEMES),
    "sammed3d": (P3D, POINT_SCHEMES),
    "vista3d": (P3D, POINT_SCHEMES),
    "segvol": ("point__interactive__3d__axial__axial_fn_error__10steps", ["box__static__3d__3d"] + POINT_SCHEMES
               + [s.replace("_error__", "_fn_error__") for s in POINT_SCHEMES]),
    "usam2_t": (P3D, USAM2_TYPES + POINT_SCHEMES + [PAIR]),
    "usam2_l": (P3D, USAM2_TYPES + [P3D, PAIR]),
    "usam2_s_em_mito": (P3D, USAM2_TYPES[1:] + [P3D, PAIR]),
    "usam2_s_em_nuclei": (P3D, USAM2_TYPES[1:] + [P3D, PAIR]),
    "nninteractive": (P3D, NNI_TYPES + POINT_SCHEMES + [PAIR]),
    "nninteractive_v1": (P3D, NNI_TYPES + POINT_SCHEMES + [PAIR]),
    "nninteractive_3dbbox": ("box__static__3d__3d", ["box__static__3d__3d"]),
}


# Models whose weights come from the Hugging Face hub at runtime (empty path in CHECKPOINT_REGISTRY)
HF_WEIGHTS = {
    "sam2": ("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt"),
    "sam2video": ("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt"),
}


def _checkpoint_available(model: str) -> bool:
    from interbench.models.registry import CHECKPOINT_REGISTRY

    if model in HF_WEIGHTS:  # skip cleanly on a machine without the cached download
        try:
            from huggingface_hub import try_to_load_from_cache
        except ImportError:
            return False
        return isinstance(try_to_load_from_cache(*HF_WEIGHTS[model]), str)
    root = os.environ.get("INTERBENCH_MODELS")
    rel = CHECKPOINT_REGISTRY.get(model, "")
    return bool(root) and (not rel or (Path(root) / rel).exists())


def _run(model: str, strategies: list[str], data_root: Path, results: Path, large: bool = False) -> dict:
    env = dict(os.environ, INTERBENCH_DATA=str(data_root))
    dataset, name, case = (LARGE_DATASET_ID, LARGE_DATASET_NAME, LARGE_CASE) if large else (DATASET_ID, DATASET_NAME, CASE)
    cmd = [sys.executable, str(Path(__file__).with_name("_run_model.py")), "--model", model, "--steps", str(STEPS),
           "--results-dir", str(results), "--dataset", str(dataset), "--strategies", *strategies]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"{model} failed:\n{proc.stderr[-3000:]}"
    gt = np.asanyarray(nib.load(str(data_root / name / "labelsTr" / f"{case}.nii.gz")).dataobj)
    out = {}
    for pred_path in sorted(results.rglob("*_pred.nii.gz")):
        rel = pred_path.relative_to(results / model)
        label = int(pred_path.name.split("_label")[1].split("_")[0])
        pred = np.asanyarray(nib.load(str(pred_path)).dataobj).astype(np.uint8)
        ref = gt == label
        inter = int(np.logical_and(pred > 0, ref).sum())
        size = int((pred > 0).sum())
        prompt = pred_path.with_name(pred_path.name.replace("_pred.nii.gz", "_prompt.json")).read_text()
        out[str(rel)] = {
            "md5": hashlib.md5(np.ascontiguousarray(pred)).hexdigest()[:16],
            "dice": round(2 * inter / (size + int(ref.sum())), 6),
            "size": size,
            "prompt": hashlib.md5(json.dumps(json.loads(prompt), sort_keys=True).encode()).hexdigest()[:16],
        }
    assert out, f"{model} wrote no predictions"
    return out


def _gpu_ready() -> str | None:
    try:
        import torch
    except ImportError:
        return "torch missing"
    return None if torch.cuda.is_available() else "no CUDA GPU"


@pytest.mark.parametrize("model", sorted(MODELS))
def test_model(model, data_root, tmp_path):
    main, every = MODELS[model]
    _check(model, [main] if MODE == "quick" else every, f"gpu_{MODE}_{model}", data_root, tmp_path)


def test_usam2_tiled(tmp_path):
    """µSAM2's tiled path: the point scheme (quick), plus box, box + points and paired clicks (full), on objects
    across the tile borders."""
    root = tmp_path / "data"
    write_large_dataset(root)
    strategies = [P3D] if MODE == "quick" else USAM2_TYPES + [P3D, PAIR]
    _check("usam2_t", strategies, f"gpu_{MODE}_usam2_t_tiled", root, tmp_path, large=True)


def _check(model: str, strategies: list[str], name: str, data_root: Path, tmp_path: Path, large: bool = False) -> None:
    reason = _gpu_ready()
    if reason:
        pytest.skip(reason)
    if not _checkpoint_available(model):
        pytest.skip(f"no checkpoint for {model} below INTERBENCH_MODELS")
    upstream = {"medsam": "medsam", "medsam2": "medsam2", "sammed2d": "sammed2d", "sammed3d": "sammed3d",
                "segvol": "segvol", "vista3d": "vista3d"}.get(model)
    if upstream:
        from interbench.models.upstream import checkout

        if not checkout(upstream).is_dir():
            pytest.skip(f"upstream code of {model} not fetched (interbench fetch-upstream {upstream})")
    got = _run(model, strategies, data_root, tmp_path / "run1", large)
    if RECORD:
        again = _run(model, strategies, data_root, tmp_path / "run2", large)
        exact = again == got
        check_reference(name, {"exact": exact, "entries": got})
        return
    from conftest import REFERENCE_DIR

    path = REFERENCE_DIR / f"{name}.json"
    if not path.exists():
        pytest.fail(f"no reference {path.name}; record it with INTERBENCH_REGRESSION_RECORD=1")
    ref = json.loads(path.read_text())
    if ref["exact"]:
        check_reference(name, {"exact": True, "entries": got})
        return
    expected = ref["entries"]
    assert set(got) == set(expected), f"{model}: different prediction files"
    bad = []
    for k, e in expected.items():
        g = got[k]
        if abs(g["dice"] - e["dice"]) > DICE_TOLERANCE or abs(g["size"] - e["size"]) > SIZE_TOLERANCE * max(e["size"], 1):
            bad.append(f"{k}: dice {e['dice']} -> {g['dice']}, size {e['size']} -> {g['size']}")
        if "/iter_0/" in k and g["prompt"] != e["prompt"]:
            bad.append(f"{k}: initial prompt changed")
    assert not bad, f"{model} (not bit-exact, checked with tolerance):\n" + "\n".join(bad[:20])


def test_medsam2_keeps_sam2_config():
    """Building MedSAM2 must leave the Hydra state of ``import sam2`` intact, so that sam2 / sam2video can still be
    built in the same process (the runner builds the configured models one after another). CPU, seconds."""
    pytest.importorskip("sam2")
    from interbench.models.upstream import path

    if not path("medsam2", "sam2/configs").is_dir():
        pytest.skip("MedSAM2 upstream code not fetched (interbench fetch-upstream)")
    from hydra import compose
    from hydra.core.global_hydra import GlobalHydra

    from interbench.models.medsam2_build import build_medsam2_video_predictor

    build_medsam2_video_predictor(ckpt_path=None, device="cpu")
    assert GlobalHydra.instance().is_initialized()
    compose(config_name="configs/sam2.1/sam2.1_hiera_l.yaml")
