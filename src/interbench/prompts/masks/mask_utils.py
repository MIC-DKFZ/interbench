"""Helpers for turning a 2D error-region slice into an image (lasso/scribble) prompt.

A lasso/scribble is a single axis-aligned slice of a binary region.  These helpers
extract that slice, crop it tightly, and package it as an :class:`ImagePrompt` with a
half-open ``interaction_bbox`` in canonical voxel space (the ``interaction_bbox`` argument
of nnInteractive's ``add_lasso_interaction`` / ``add_scribble_interaction``).  Because the
interaction lives on one slice, the through-plane axis of the bbox has size 1.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from skimage.morphology import skeletonize

from interbench.prompts.boxes.box_utils import _bbox_nd
from interbench.prompts.prompt_types import ImagePrompt

# Width-2 stroke: a 2x2 structuring element, matching nnInteractive's scribble thickness.
_SCRIBBLE_KERNEL = np.ones((2, 2), dtype=bool)


def extract_slice_roi(
    mask: np.ndarray, axis: int, slice: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return ``(roi2d, min2d, max2d)`` for the tight 2D crop of ``mask`` on ``slice``.

    ``roi2d`` is the cropped boolean region; ``min2d`` / ``max2d`` are its inclusive
    2D min/max coordinates (in the order of the two in-plane axes) within the full slice.
    Returns ``None`` when the slice is empty.
    """
    sl = np.moveaxis(mask, axis, 0)[int(slice)].astype(bool)
    bb_min, bb_max = _bbox_nd(sl)
    if bb_min is None:
        return None
    roi2d = sl[bb_min[0] : bb_max[0] + 1, bb_min[1] : bb_max[1] + 1]
    return roi2d, bb_min, bb_max


def make_image_prompt(
    region2d: np.ndarray, axis: int, slice: int, min2d: np.ndarray, kind: str
) -> ImagePrompt:
    """Wrap a cropped 2D region as an :class:`ImagePrompt` with a half-open bbox.

    ``region2d`` is already cropped to its bounding box; ``min2d`` locates that crop
    within the full slice (in-plane-axis order).
    """
    other_axes = [ax for ax in range(3) if ax != axis]
    crop = np.expand_dims(region2d.astype(np.uint8), axis=axis)

    bbox: list[list[int]] = [[0, 0], [0, 0], [0, 0]]
    bbox[axis] = [int(slice), int(slice) + 1]
    for local, orig in enumerate(other_axes):
        lo = int(min2d[local])
        bbox[orig] = [lo, lo + int(region2d.shape[local])]

    return ImagePrompt(kind=kind, image=crop, bbox=bbox)


def roi_to_scribble(roi2d: np.ndarray) -> np.ndarray:
    """Turn a 2D ROI into a width-2 scribble along its skeleton (centerline).

    Skeletonise the ROI (padded so foreground touching the border still thins
    correctly), thicken with a 2x2 dilation kernel, then mask back with the ROI so the
    dilation never escapes the region.
    """
    padded = np.pad(roi2d, [(1, 1), (1, 1)], mode="constant", constant_values=0)
    skeleton = skeletonize(padded)[1:-1, 1:-1]
    thick = binary_dilation(skeleton, structure=_SCRIBBLE_KERNEL)
    return thick & roi2d
