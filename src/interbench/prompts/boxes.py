"""Bounding-box prompt generation utilities."""

import numpy as np
from interbench.prompts.prompt_types import Prompt


def _bbox_nd(mask: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return tight bounding box around a 2D or 3D binary mask.

    Returns
    -------
    min_coords : np.ndarray or None
        Minimum coordinate of foreground pixels/voxels.
    max_coords : np.ndarray or None
        Maximum coordinate of foreground pixels/voxels.
    """
    if mask.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D mask, got shape {mask.shape}")

    coords = np.argwhere(mask)

    if coords.size == 0:
        return None, None

    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)

    return min_coords, max_coords


def _get_perturb_parameters(perturb_range, dims, rng):
    perturb_glob = rng.uniform(perturb_range[0], perturb_range[1], size=dims)
    frac = rng.rand(*perturb_glob.shape)
    perturb_min = perturb_glob * frac * rng.choice([-1, 1], size=dims)
    perturb_max = perturb_glob * (1 - frac) * rng.choice([-1, 1], size=dims)
    return perturb_min, perturb_max


def _apply_perturbation(bbox, perturb_parameters):
    bb_min, bb_max = bbox
    size = (bb_max - bb_min).astype(float)
    perturb_min, perturb_max = perturb_parameters
    # Apply Perturbation
    bb_min = np.rint(bb_min + perturb_min * size).astype(int)
    bb_max = np.rint(bb_max + perturb_max * size).astype(int)
    # Ensure Order
    return np.minimum(bb_min, bb_max), np.maximum(bb_min, bb_max)


def _clamp_bbox(bbox, mask):
    bb_min, bb_max = bbox
    bb_min = np.maximum(np.floor(bb_min), 0)
    bb_max = np.minimum(np.ceil(bb_max), np.array(mask.shape) - 1)
    return bb_min.astype(int), bb_max.astype(int)


######### Real Functions


def box_3d(mask: np.ndarray, perturb_range=None, seed=None) -> Prompt:
    """Return the tight 3D bounding box as a ``Prompt``."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
    bb_min, bb_max = _bbox_nd(mask)
    if bb_min is None:
        return Prompt()
    if perturb_range is not None:
        rng = np.random.RandomState(seed)
        perturb_parameters = _get_perturb_parameters(perturb_range, 3, rng)
        bb_min, bb_max = _apply_perturbation((bb_min, bb_max), perturb_parameters)

    bb_min, bb_max = _clamp_bbox((bb_min, bb_max), mask)
    return Prompt(boxes_3d=(bb_min, bb_max), boxes_3d_label=1)


def boxes_2d_per_slice(mask: np.ndarray, perturb_range=None, seed=None) -> Prompt:
    """Return per-slice tight 2D boxes for all foreground-containing slices."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
    boxes_2d: dict[int, np.ndarray] = {}
    boxes_2d_labels: dict[int, int] = {}
    rng = np.random.RandomState(seed)
    for s in range(mask.shape[0]):
        sl = mask[s]
        bb_min, bb_max = _bbox_nd(sl)
        if bb_min is not None:
            if perturb_range is not None:
                perturb_parameters = _get_perturb_parameters(perturb_range, 2, rng)
                bb_min, bb_max = _apply_perturbation((bb_min, bb_max), perturb_parameters)
            bb_min, bb_max = _clamp_bbox((bb_min, bb_max), sl)
            j_min, k_min = bb_min.astype(int)
            j_max, k_max = bb_max.astype(int)
            boxes_2d[int(s)] = np.array([j_min, k_min, j_max, k_max], dtype=int)
            boxes_2d_labels[int(s)] = 1
    return Prompt(boxes_2d=boxes_2d, boxes_2d_labels=boxes_2d_labels)


def boxes_2d_per_slice_from_3d(mask: np.ndarray, perturb_range=None, seed=None) -> Prompt:
    """Project one tight 3D box into 2D boxes over its covered slice range."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
    bb_min, bb_max = _bbox_nd(mask)
    if bb_min is None:
        return Prompt()

    if perturb_range is not None:
        rng = np.random.RandomState(seed)
        perturb_parameters = _get_perturb_parameters(perturb_range, 3, rng)
        perturb_parameters[0][0] = 0  # no change in z since we cannot predict the full vol otherwise
        perturb_parameters[1][0] = 0
        bb_min, bb_max = _apply_perturbation((bb_min, bb_max), perturb_parameters)
        bb_min, bb_max = _clamp_bbox((bb_min, bb_max), mask)

    boxes_2d: dict[int, np.ndarray] = {}
    boxes_2d_labels: dict[int, int] = {}

    i_min, j_min, k_min = bb_min.astype(int)
    i_max, j_max, k_max = bb_max.astype(int)
    for i in range(i_min, i_max + 1):
        boxes_2d[int(i)] = np.array([j_min, k_min, j_max, k_max], dtype=int)
        boxes_2d_labels[int(i)] = 1
    return Prompt(boxes_2d=boxes_2d, boxes_2d_labels=boxes_2d_labels)


def box_2d_middle_slice(mask: np.ndarray, perturb_range=None, seed=None) -> Prompt:
    """Return a tight 2D box on the middle slice of the 3D foreground extent."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}")

    bb_min, bb_max = _bbox_nd(mask)
    if bb_min is None:
        return Prompt()

    i_min, _, _ = bb_min.astype(int)
    i_max, _, _ = bb_max.astype(int)
    target_mid = (i_min + i_max) / 2.0

    fg_slices = np.where(mask.any(axis=(1, 2)))[0]
    if len(fg_slices) == 0:
        return Prompt()

    # Ensure the selected slice is not empty.
    mid = int(fg_slices[np.argmin(np.abs(fg_slices - target_mid))])

    sl = mask[mid]
    bb_min, bb_max = _bbox_nd(sl)
    if bb_min is None:
        return Prompt()

    if perturb_range is not None:
        rng = np.random.RandomState(seed)
        perturb_parameters = _get_perturb_parameters(perturb_range, 3, rng)
        bb_min, bb_max = _apply_perturbation(
            (bb_min, bb_max), (perturb_parameters[0][1:], perturb_parameters[1][1:])
        )
    bb_min, bb_max = _clamp_bbox((bb_min, bb_max), sl)
    j_min, k_min = bb_min.astype(int)
    j_max, k_max = bb_max.astype(int)
    return Prompt(
        boxes_2d={mid: np.array([j_min, k_min, j_max, k_max], dtype=int)},
        boxes_2d_labels={mid: 1},
    )


def box_2d_middle_slice_from_3d(mask: np.ndarray, perturb_range=None, seed=None) -> Prompt:
    """Return middle-slice 2D box using in-plane extents from the tight 3D box."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}")

    bb_min, bb_max = _bbox_nd(mask)
    if bb_min is None:
        return Prompt()

    if perturb_range is not None:
        rng = np.random.RandomState(seed)
        perturb_parameters = _get_perturb_parameters(perturb_range, 3, rng)
        bb_min, bb_max = _apply_perturbation((bb_min, bb_max), perturb_parameters)
    bb_min, bb_max = _clamp_bbox((bb_min, bb_max), mask)

    i_min, j_min, k_min = bb_min.astype(int)
    i_max, j_max, k_max = bb_max.astype(int)
    target_mid = (i_min + i_max) / 2.0

    fg_slices = np.where(mask.any(axis=(1, 2)))[0]
    if len(fg_slices) == 0:
        return Prompt()

    # Ensure the selected slice is not empty.
    mid = int(fg_slices[np.argmin(np.abs(fg_slices - target_mid))])

    return Prompt(
        boxes_2d={mid: np.array([j_min, k_min, j_max, k_max], dtype=int)},
        boxes_2d_labels={mid: 1},
    )
