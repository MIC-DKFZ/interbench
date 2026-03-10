"""Point prompt generation from ground-truth masks.

All functions return ``Prompt`` objects with coordinates in image voxel
space (i, j, k) where axis 0 is the through-plane (slice) dimension.
"""

from __future__ import annotations

import numpy as np
from skimage.measure import label as cc_label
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
        labeled = cc_label(sl)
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
