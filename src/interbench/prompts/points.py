"""Point prompt generation from ground-truth masks.

All functions return ``Prompt`` objects with coordinates in image voxel
space (i, j, k) where axis 0 is the through-plane (slice) dimension.
"""

from __future__ import annotations

import cc3d
import edt
import numpy as np
from skimage.morphology import dilation, disk

from interbench.prompts.types import Prompt


def random_fg_points_per_slice(
    gt: np.ndarray, n_per_slice: int, seed: int | None = None
) -> Prompt:
    """Sample *n_per_slice* random foreground points on every slice with FG."""
    rng = np.random.RandomState(seed)
    coords_list: list[np.ndarray] = []

    for s in range(gt.shape[0]):
        fg = np.argwhere(gt[s] == 1)
        if len(fg) == 0:
            continue
        n = min(n_per_slice, len(fg))
        idx = rng.choice(len(fg), size=n_per_slice, replace=(len(fg) < n_per_slice))
        pts = fg[idx]  # (n, 2) — (j, k)
        slice_col = np.full((len(pts), 1), s, dtype=int)
        coords_list.append(np.hstack([slice_col, pts]))

    if not coords_list:
        return Prompt()
    coords = np.vstack(coords_list)  # (N, 3) — (i, j, k)
    labels = np.ones(len(coords), dtype=np.int8)
    return Prompt(points=coords, point_labels=labels)


def center_of_largest_cc_per_slice(gt: np.ndarray) -> Prompt:
    """One foreground point per slice at the centroid of the largest CC."""
    coords_list: list[np.ndarray] = []

    for s in range(gt.shape[0]):
        sl = gt[s]
        if sl.sum() == 0:
            continue
        labeled = cc3d.connected_components(sl.astype(np.uint8))
        largest_label = np.argmax(np.bincount(labeled.flat)[1:]) + 1
        fg = np.argwhere(labeled == largest_label)
        centroid = fg.mean(axis=0).round().astype(int)
        # Snap to nearest actual foreground voxel
        dists = np.linalg.norm(fg - centroid, axis=1)
        nearest = fg[dists.argmin()]
        coords_list.append(np.array([s, nearest[0], nearest[1]]))

    if not coords_list:
        return Prompt()
    coords = np.array(coords_list)
    labels = np.ones(len(coords), dtype=np.int8)
    return Prompt(points=coords, point_labels=labels)


def random_fg_points_3d(
    gt: np.ndarray, n_points: int, seed: int | None = None
) -> Prompt:
    """Sample *n_points* random foreground voxels from the 3D volume."""
    rng = np.random.RandomState(seed)
    fg = np.argwhere(gt == 1)
    if len(fg) == 0:
        return Prompt()
    n = min(n_points, len(fg))
    idx = rng.choice(len(fg), size=n, replace=False)
    coords = fg[idx]  # (n, 3) — (i, j, k)
    labels = np.ones(n, dtype=np.int8)
    return Prompt(points=coords, point_labels=labels)


def centroid_3d(gt: np.ndarray) -> Prompt:
    """Single point at the centre of mass, snapped to nearest FG voxel."""
    fg = np.argwhere(gt == 1)
    if len(fg) == 0:
        return Prompt()
    centroid = fg.mean(axis=0).round().astype(int)
    dists = np.linalg.norm(fg - centroid, axis=1)
    nearest = fg[dists.argmin()]
    return Prompt(
        points=nearest[np.newaxis],
        point_labels=np.array([1], dtype=np.int8),
    )


def mixed_pos_neg_points_per_slice(
    gt: np.ndarray, n_per_slice: int, seed: int | None = None
) -> Prompt:
    """~50/50 positive/negative points per slice; negatives near boundary."""
    rng = np.random.RandomState(seed)
    n_pos = n_per_slice // 2 + n_per_slice % 2
    n_neg = n_per_slice // 2

    all_coords: list[np.ndarray] = []
    all_labels: list[int] = []

    # Create a border region by dilating the GT in-plane
    struct_inner = disk(2)[np.newaxis]
    struct_outer = disk(3)[np.newaxis]
    gt_dilated = dilation(gt, footprint=struct_inner)
    gt_dilated2 = dilation(gt_dilated, footprint=struct_outer)
    border = gt_dilated2.astype(np.uint8) - gt_dilated.astype(np.uint8)

    for s in range(gt.shape[0]):
        # Positive
        fg = np.argwhere(gt[s] == 1)
        if len(fg) == 0:
            continue
        n_actual_pos = min(n_pos, len(fg))
        idx = rng.choice(len(fg), size=n_actual_pos, replace=False)
        for pt in fg[idx]:
            all_coords.append([s, pt[0], pt[1]])
            all_labels.append(1)

        # Negative — from border region
        bg = np.argwhere(border[s] == 1)
        if len(bg) == 0:
            continue
        n_actual_neg = min(n_neg, len(bg))
        idx = rng.choice(len(bg), size=n_actual_neg, replace=False)
        for pt in bg[idx]:
            all_coords.append([s, pt[0], pt[1]])
            all_labels.append(0)

    if not all_coords:
        return Prompt()
    return Prompt(
        points=np.array(all_coords),
        point_labels=np.array(all_labels, dtype=np.int8),
    )


# ---------------------------------------------------------------------------
# Interactive refinement helpers
# ---------------------------------------------------------------------------

def sample_misclassified_point(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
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


# ---------------------------------------------------------------------------
# Positive-only interactive refinement helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# EDT-based center point prompts
# ---------------------------------------------------------------------------

def edt_center_point_3d(
    gt: np.ndarray, seed: int | None = None, noise_sigma: float = 0.0
) -> Prompt:
    """Single point at the EDT-maximum of the foreground (furthest from boundary).

    With ``noise_sigma > 0`` the point is sampled from FG voxels weighted by
    ``exp(-noise_sigma * (max_edt - edt_value))`` — higher sigma spreads the
    distribution away from the exact center.
    """
    fg = np.argwhere(gt == 1)
    if len(fg) == 0:
        return Prompt()

    dt = edt.edt(gt.astype(np.uint32))

    if noise_sigma <= 0:
        idx = np.argmax(dt[gt == 1])
        coord = fg[idx]
    else:
        rng = np.random.RandomState(seed)
        edt_vals = dt[gt == 1]
        weights = np.exp(-noise_sigma * (edt_vals.max() - edt_vals))
        weights /= weights.sum()
        idx = rng.choice(len(fg), p=weights)
        coord = fg[idx]

    return Prompt(
        points=coord[np.newaxis],
        point_labels=np.array([1], dtype=np.int8),
    )


def edt_center_point_per_slice(
    gt: np.ndarray, seed: int | None = None, noise_sigma: float = 0.0
) -> Prompt:
    """One EDT-center point per foreground slice."""
    rng = np.random.RandomState(seed)
    coords_list: list[np.ndarray] = []

    for s in range(gt.shape[0]):
        sl = gt[s]
        if sl.sum() == 0:
            continue
        dt = edt.edt(sl.astype(np.uint32))
        fg = np.argwhere(sl == 1)

        if noise_sigma <= 0:
            idx = np.argmax(dt[sl == 1])
        else:
            edt_vals = dt[sl == 1]
            weights = np.exp(-noise_sigma * (edt_vals.max() - edt_vals))
            weights /= weights.sum()
            idx = rng.choice(len(fg), p=weights)

        coords_list.append(np.array([s, fg[idx][0], fg[idx][1]]))

    if not coords_list:
        return Prompt()
    coords = np.array(coords_list)
    return Prompt(points=coords, point_labels=np.ones(len(coords), dtype=np.int8))


# ---------------------------------------------------------------------------
# CC-based correction prompts (target largest error region)
# ---------------------------------------------------------------------------

def sample_largest_error_cc_point(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Sample a point from the *largest* connected component of the error mask.

    A smarter corrective strategy than random sampling: always targets the
    worst-predicted region first.
    """
    rng = np.random.RandomState(seed)
    error = (pred != gt).astype(np.uint8)
    if error.sum() == 0:
        return Prompt()

    labeled = cc3d.connected_components(error)
    # Label 0 = background → skip in bincount
    counts = np.bincount(labeled.flat)
    counts[0] = 0
    largest = np.argmax(counts)
    fg = np.argwhere(labeled == largest)
    coord = fg[rng.randint(len(fg))]
    label = int(gt[tuple(coord)])
    return Prompt(
        points=coord[np.newaxis],
        point_labels=np.array([label], dtype=np.int8),
    )


def sample_largest_error_cc_point_per_slice(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Per-slice variant: one point from the largest error CC per active slice."""
    rng = np.random.RandomState(seed)
    coords_list: list[np.ndarray] = []
    labels_list: list[int] = []

    for s in range(gt.shape[0]):
        if gt[s].sum() == 0 and pred[s].sum() == 0:
            continue
        error = (pred[s] != gt[s]).astype(np.uint8)
        if error.sum() == 0:
            continue
        labeled = cc3d.connected_components(error)
        counts = np.bincount(labeled.flat)
        counts[0] = 0
        largest = np.argmax(counts)
        fg = np.argwhere(labeled == largest)
        jk = fg[rng.randint(len(fg))]
        coords_list.append(np.array([s, jk[0], jk[1]]))
        labels_list.append(int(gt[s, jk[0], jk[1]]))

    if not coords_list:
        return Prompt()
    return Prompt(
        points=np.array(coords_list),
        point_labels=np.array(labels_list, dtype=np.int8),
    )


def merge_prompts(a: Prompt, b: Prompt) -> Prompt:
    """Concatenate the point prompts of *a* and *b* into a single ``Prompt``.

    Non-point fields are taken from *b* (the newer prompt).
    """
    if not a.has_points and not b.has_points:
        return Prompt()
    if not a.has_points:
        return b
    if not b.has_points:
        return a
    return Prompt(
        points=np.concatenate([a.points, b.points], axis=0),
        point_labels=np.concatenate([a.point_labels, b.point_labels], axis=0),
        boxes_3d=b.boxes_3d,
        boxes_2d=b.boxes_2d,
        mask=b.mask,
    )
