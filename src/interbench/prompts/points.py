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
from interbench.prompts.boxes import _bbox_nd


def _centroid_nd(gt: np.ndarray) -> np.ndarray | None:
    """Single FG point near the center of mass for 2D or 3D masks.

    For 2D masks, coordinates are lifted to 3D prompt space as ``[0, j, k]``.
    """
    if gt.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D mask, got shape {gt.shape}")

    fg = np.argwhere(gt == 1)
    if len(fg) == 0:
        return None

    centroid = fg.mean(axis=0).round().astype(int)
    dists = np.linalg.norm(fg - centroid, axis=1)
    nearest = fg[dists.argmin()]
    if gt.ndim == 2:
        nearest = np.array([nearest[0], nearest[1]], dtype=int)

    return nearest


# --- Centroid --- #
def point_3d_centroid(
    gt: np.ndarray,
) -> Prompt:
    """Single point near center of mass for the 3D mask with optional noise."""
    if gt.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {gt.shape}")
    point = _centroid_nd(gt)
    if point is None:
        return Prompt()
    return Prompt(points=point[np.newaxis], point_labels=np.array([1], dtype=np.int8))


def points_2d_centroid_per_slice(
    gt: np.ndarray,
) -> Prompt:
    """One foreground point per slice from largest CC centroid with optional noise."""
    if gt.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {gt.shape}")
    coords_list: list[np.ndarray] = []

    for s in range(gt.shape[0]):
        sl = gt[s]
        if not np.any(sl):
            continue
        labeled = cc3d.connected_components(sl.astype(np.uint8))
        largest_label = np.argmax(np.bincount(labeled.flat)[1:]) + 1
        mask_largest = labeled == largest_label
        centroid_2d = _centroid_nd(mask_largest)
        coords_list.append(np.array([s, centroid_2d[0], centroid_2d[1]], dtype=int))
    if not coords_list:
        return Prompt()
    coords = np.array(coords_list)
    labels = np.ones(len(coords), dtype=np.int8)
    return Prompt(points=coords, point_labels=labels)


# --- EDT Center --- #
def _edt_center_from_mask(
    mask: np.ndarray,
    perturb_range: tuple[float, float] | None = None,
    rng=None,
) -> np.ndarray | None:
    """Return EDT-center coordinate for a 2D/3D binary mask (in full mask coords)."""
    if mask.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D mask, got shape {mask.shape}")

    bb_min, bb_max = _bbox_nd(mask)
    if bb_min is None:
        return None
    slices = tuple(slice(int(lo), int(hi) + 1) for lo, hi in zip(bb_min, bb_max))
    crop = mask[slices]

    dt = edt.edt(crop.astype(np.uint32))

    if perturb_range is None:
        edt_center = np.array(np.unravel_index(np.argmax(dt), dt.shape), dtype=int)
        # max_mask = np.isclose(dt, dt.max())
        # max_coords = np.argwhere(max_mask)
        # edt_center = max_coords[rng.randint(len(max_coords))].astype(int)
    else:
        dmax = float(dt.max())
        relative_dt = dt / dmax

        rel_range = 1.0 - np.array(perturb_range)
        rel_range.sort()

        candidate_mask = crop & (relative_dt >= rel_range[0]) & (relative_dt <= rel_range[1])
        candidates = np.argwhere(candidate_mask)

        if len(candidates) > 0:
            edt_center = candidates[rng.randint(len(candidates))]
        else:
            # fallback: choose foreground point closest to target difficulty
            target_perturb = float(np.mean(perturb_range))
            target_relative_dt = 1.0 - target_perturb

            fg_candidates = np.argwhere(crop)
            if len(fg_candidates) == 0:
                return None

            fg_relative_dt = relative_dt[tuple(fg_candidates.T)]
            best_idx = np.argmin(np.abs(fg_relative_dt - target_relative_dt))
            edt_center = fg_candidates[best_idx]

    edt_center = bb_min + edt_center

    return edt_center


def point_3d_edt_center(
    gt: np.ndarray,
    seed: int | None = None,
    perturb_range: tuple[float, float] | None = None,
) -> Prompt:
    """Single foreground point at EDT center for a 3D mask with optional perturbation."""
    rng = np.random.RandomState(seed)
    edt_center = _edt_center_from_mask(gt, perturb_range, rng)
    if edt_center is None:
        return Prompt()
    return Prompt(
        points=edt_center[np.newaxis],
        point_labels=np.array([1], dtype=np.int8),
    )


def points_2d_edt_center_per_slice(
    gt: np.ndarray,
    perturb_range: tuple[float, float] | None = None,
    seed: int | None = None,
) -> Prompt:
    """One foreground EDT-center point per slice with optional perturbation."""
    rng = np.random.RandomState(seed)
    coords_list = []
    for i in range(gt.shape[0]):
        sl = gt[i]
        if not np.any(sl):
            continue
        edt_center = _edt_center_from_mask(sl, perturb_range, rng)
        if edt_center is None:
            continue
        coords_list.append(np.array([i, edt_center[0], edt_center[1]], dtype=int))
    if not coords_list:
        return Prompt()
    coords = np.array(coords_list, dtype=int)
    labels = np.ones(len(coords), dtype=np.int8)
    return Prompt(points=coords, point_labels=labels)
