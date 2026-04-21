"""Bounding-box prompt generation from ground-truth masks.

Coordinates are in image voxel space (i, j, k), axis 0 = through-plane.
"""

from __future__ import annotations

import numpy as np

from interbench.prompts.types import Prompt


def tight_box_3d(gt: np.ndarray) -> Prompt:
    """Minimal axis-aligned 3D bounding box around the foreground."""
    return _box_3d(gt, jitter=False)


def jittered_box_3d(
    gt: np.ndarray,
    seed: int | None = None,
    jitter_frac: float = 0.05,
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> Prompt:
    """3D bounding box with random jitter, shift, and scale."""
    bb_min, bb_max = _box_bounds_3d(
        gt,
        jitter=True,
        seed=seed,
        jitter_frac=jitter_frac,
        scale_range=scale_range,
    )
    if bb_min is None:
        return Prompt()
    return Prompt(boxes_3d=(bb_min, bb_max))


def tight_box_per_slice(gt: np.ndarray) -> Prompt:
    """Per-slice tight 2D bounding box for every slice with foreground."""
    boxes_2d: dict[int, np.ndarray] = {}
    for s in range(gt.shape[0]):
        sl = gt[s]
        if sl.sum() == 0:
            continue
        j_any = np.any(sl, axis=1)
        k_any = np.any(sl, axis=0)
        jmin, jmax = np.where(j_any)[0][[0, -1]]
        kmin, kmax = np.where(k_any)[0][[0, -1]]
        boxes_2d[s] = np.array([jmin, kmin, jmax, kmax])
    return Prompt(boxes_2d=boxes_2d)


def box_from_3d_per_slice(gt: np.ndarray) -> Prompt:
    """Project the 3D tight box into per-slice 2D boxes."""
    bb_min, bb_max = _box_bounds_3d(gt, jitter=False)
    if bb_min is None:
        return Prompt()
    boxes_2d: dict[int, np.ndarray] = {}
    for s in range(bb_min[0], bb_max[0] + 1):
        boxes_2d[s] = np.array([bb_min[1], bb_min[2], bb_max[1], bb_max[2]])
    return Prompt(boxes_2d=boxes_2d)


def jittered_box_from_3d_per_slice(
    gt: np.ndarray,
    seed: int | None = None,
    jitter_frac: float = 0.05,
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> Prompt:
    """Project the jittered 3D box into per-slice 2D boxes.

    Using the same ``seed``, ``jitter_frac`` and ``scale_range`` yields the
    exact same jittered 3D box as ``jittered_box_3d`` and then slices it.
    """
    bb_min, bb_max = _box_bounds_3d(
        gt,
        jitter=True,
        seed=seed,
        jitter_frac=jitter_frac,
        scale_range=scale_range,
    )
    if bb_min is None:
        return Prompt()
    boxes_2d: dict[int, np.ndarray] = {}
    for s in range(bb_min[0], bb_max[0] + 1):
        boxes_2d[s] = np.array([bb_min[1], bb_min[2], bb_max[1], bb_max[2]])
    return Prompt(boxes_2d=boxes_2d)


def jittered_box_2d_middle_slice(
    gt: np.ndarray,
    seed: int | None = None,
    jitter_frac: float = 0.05,
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> Prompt:
    """Jittered 2D box on the middle foreground slice (by 3D jittered bbox centre)."""
    bb_min, bb_max = _box_bounds_3d(
        gt, jitter=True, seed=seed, jitter_frac=jitter_frac, scale_range=scale_range,
    )
    if bb_min is None:
        return Prompt()
    mid = int((bb_min[0] + bb_max[0]) // 2)
    return Prompt(boxes_2d={mid: np.array([bb_min[1], bb_min[2], bb_max[1], bb_max[2]])})


def box_2d_middle_slice(gt: np.ndarray) -> Prompt:
    """Tight 2D box on the middle foreground slice (by 3D bbox centre)."""
    bb_min, bb_max = _get_bb3d(gt)
    if bb_min is None:
        return Prompt()
    mid = (bb_min[0] + bb_max[0]) // 2
    sl = gt[mid]
    if sl.sum() == 0:
        # Fallback: use (j, k) extent from 3D box
        return Prompt(boxes_2d={int(mid): np.array([bb_min[1], bb_min[2], bb_max[1], bb_max[2]])})
    j_any = np.any(sl, axis=1)
    k_any = np.any(sl, axis=0)
    jmin, jmax = np.where(j_any)[0][[0, -1]]
    kmin, kmax = np.where(k_any)[0][[0, -1]]
    return Prompt(boxes_2d={int(mid): np.array([jmin, kmin, jmax, kmax])})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_bb3d(mask: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    i_any = np.any(mask, axis=(1, 2))
    j_any = np.any(mask, axis=(0, 2))
    k_any = np.any(mask, axis=(0, 1))
    if not i_any.any():
        return None, None
    imin, imax = np.where(i_any)[0][[0, -1]]
    jmin, jmax = np.where(j_any)[0][[0, -1]]
    kmin, kmax = np.where(k_any)[0][[0, -1]]
    return np.array([imin, jmin, kmin]), np.array([imax, jmax, kmax])


def _box_3d(
    gt: np.ndarray,
    jitter: bool = False,
    seed: int | None = None,
    jitter_frac: float = 0.05,
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> Prompt:
    bb_min, bb_max = _box_bounds_3d(
        gt,
        jitter=jitter,
        seed=seed,
        jitter_frac=jitter_frac,
        scale_range=scale_range,
    )
    if bb_min is None:
        return Prompt()
    return Prompt(boxes_3d=(bb_min, bb_max))


def _box_bounds_3d(
    gt: np.ndarray,
    jitter: bool = False,
    seed: int | None = None,
    jitter_frac: float = 0.05,
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return 3D box bounds, optionally with deterministic jitter."""
    bb_min, bb_max = _get_bb3d(gt)
    if bb_min is None:
        return None, None

    if not jitter:
        return bb_min, bb_max

    rng = np.random.RandomState(seed)
    size = (bb_max - bb_min).astype(float)
    # Random scale
    scale = rng.uniform(scale_range[0], scale_range[1])
    center = (bb_min + bb_max) / 2.0
    half = size * scale / 2.0
    bb_min_f = center - half
    bb_max_f = center + half
    # Random shift
    shift = rng.uniform(-jitter_frac, jitter_frac, size=3) * size
    bb_min_f += shift
    bb_max_f += shift
    # Clamp
    bb_min = np.maximum(np.floor(bb_min_f).astype(int), 0)
    bb_max = np.minimum(np.ceil(bb_max_f).astype(int), np.array(gt.shape) - 1)
    return bb_min, bb_max
