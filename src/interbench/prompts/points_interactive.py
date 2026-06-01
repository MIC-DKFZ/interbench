"""Point prompt generation from ground-truth masks.

All functions return ``Prompt`` objects with coordinates in image voxel
space (i, j, k) where axis 0 is the through-plane (slice) dimension.
"""

from __future__ import annotations

import cc3d
import edt
import numpy as np
from skimage.morphology import dilation, disk

from interbench.prompts.prompt_types import Prompt


def sample_misclassified_point(pred: np.ndarray, gt: np.ndarray, seed: int | None = None) -> Prompt:
    """Sample ONE random misclassified voxel as a corrective point prompt.

    The point label is the ground-truth value at that voxel:
    1 for false negatives (model missed it), 0 for false positives (model
    hallucinated it).

    Returns an empty ``Prompt`` if the prediction is already perfect.
    """
    rng = np.random.RandomState(seed)
    misclassified = np.argwhere(pred != gt)  # (N, 3)
    if len(misclassified) == 0:
        return Prompt()
    idx = rng.randint(len(misclassified))
    coord = misclassified[idx]  # (3,) — (i, j, k)
    label = int(gt[tuple(coord)])  # 1 = FN, 0 = FP
    return Prompt(
        points=coord[np.newaxis],
        point_labels=np.array([label], dtype=np.int8),
    )


def sample_misclassified_point_per_slice(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Sample ONE random misclassified voxel per active slice as corrective points.

    Active slices are those where either ``gt`` or ``pred`` contains foreground.
    The point label is the ground-truth value at the sampled voxel:
    1 for false negatives, 0 for false positives.

    Returns an empty ``Prompt`` if all active slices are already predicted
    correctly.
    """
    rng = np.random.RandomState(seed)
    coords_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for s in range(gt.shape[0]):
        if gt[s].sum() == 0 and pred[s].sum() == 0:
            continue
        misclassified = np.argwhere(pred[s] != gt[s])
        if len(misclassified) == 0:
            continue
        jk = misclassified[rng.randint(len(misclassified))]
        coords_list.append(np.array([s, jk[0], jk[1]]))
        labels_list.append(int(gt[s, jk[0], jk[1]]))

    if not coords_list:
        return Prompt()
    return Prompt(
        points=np.array(coords_list),
        point_labels=np.array(labels_list, dtype=np.int8),
    )


def sample_false_negative_point(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Sample ONE random false-negative voxel (GT=1, pred=0) as a positive corrective point.

    Returns an empty ``Prompt`` when no false negatives remain.
    """
    rng = np.random.RandomState(seed)
    fn = np.argwhere((gt == 1) & (pred == 0))
    if len(fn) == 0:
        return Prompt()
    coord = fn[rng.randint(len(fn))]
    return Prompt(
        points=coord[np.newaxis],
        point_labels=np.array([1], dtype=np.int8),
    )


def sample_false_negative_point_per_slice(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Sample ONE random false-negative voxel per active slice as positive corrective points.

    Returns an empty ``Prompt`` when no false negatives remain on any active slice.
    """
    rng = np.random.RandomState(seed)
    coords_list: list[np.ndarray] = []

    for s in range(gt.shape[0]):
        if gt[s].sum() == 0:
            continue
        fn = np.argwhere((gt[s] == 1) & (pred[s] == 0))
        if len(fn) == 0:
            continue
        jk = fn[rng.randint(len(fn))]
        coords_list.append(np.array([s, jk[0], jk[1]]))

    if not coords_list:
        return Prompt()
    return Prompt(
        points=np.array(coords_list),
        point_labels=np.ones(len(coords_list), dtype=np.int8),
    )
