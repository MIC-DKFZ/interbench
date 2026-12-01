"""Prompt simulation: every registered strategy must produce exactly the stored prompts (CPU, seconds)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy import ndimage

import interbench.strategies  # noqa: F401  (fills the strategy registry)
from interbench.io.datasets import binarize_gt, expand_label_dict, get_dataset_path, get_label_dict
from interbench.runner import MAX_RS_SEED, _derive_case_seed
from interbench.strategies import get_strategy
from interbench.strategies.registry import STRATEGY_REGISTRY

from conftest import check_reference
from phantom import CASE, DATASET_ID, make_phantom, phantom_md5

BASE_SEED = 42


def describe(prompt) -> str:
    """Digest of everything a prompt hands to a model (points, boxes, lasso / scribble crops)."""
    d = prompt.to_json()
    if prompt.has_image_prompts:
        d["image_prompts"] = [
            [ip.kind, np.asarray(ip.bbox).tolist(), hashlib.md5(np.ascontiguousarray(ip.image, dtype=np.uint8)).hexdigest()]
            for ip in prompt.image_prompts
        ]
        d["image_prompt_labels"] = np.asarray(prompt.image_prompt_labels).tolist()
    return hashlib.md5(json.dumps(d, sort_keys=True, default=int).encode()).hexdigest()[:16]


def previous_predictions(gt: np.ndarray) -> dict[str, np.ndarray]:
    """Two fixed imperfect predictions: under-segmented (eroded) and over-segmented + shifted (FP and FN)."""
    under = ndimage.binary_erosion(gt, iterations=2).astype(np.uint8)
    over = np.roll(ndimage.binary_dilation(gt, iterations=2), 3, axis=2).astype(np.uint8)
    return {"under": under, "over": over}


def test_phantom_is_unchanged():
    check_reference("phantom", {"md5": phantom_md5()})


def test_objects(data_root):
    _, labels = make_phantom()
    ds = get_dataset_path(DATASET_ID)
    check_reference("objects", {"objects": [list(x) for x in expand_label_dict(get_label_dict(ds), labels)]})


def test_every_strategy():
    _, labels = make_phantom()
    objects = {1: "organ", 2: "lesion", 3: "vessel", 4: "nodule_a", 5: "nodule_b"}
    digests = {}
    for name in sorted(STRATEGY_REGISTRY):
        strategy = get_strategy(name)
        for label_id, label_name in objects.items():
            gt = binarize_gt(labels, label_id)
            seed = _derive_case_seed(BASE_SEED, DATASET_ID, name, CASE, label_id)
            digests[f"{name}|{label_name}|initial"] = describe(strategy.generate(gt, seed=seed))
            if not strategy.is_interactive:
                continue
            for prev_name, prev in previous_predictions(gt).items():
                for step in (1, 2):
                    step_seed = (seed + 1000 + step) % MAX_RS_SEED
                    correction = strategy.generate_correction(prev, gt, seed=step_seed)
                    digests[f"{name}|{label_name}|{prev_name}|step{step}"] = describe(correction)
    check_reference("prompts", digests)
