"""Bounding-box prompt generation utilities for interpolated 3D box segments."""

from __future__ import annotations

import numpy as np

from interbench.prompts.prompt_types import Prompt
from interbench.prompts.boxes.box_utils import _bbox_nd


def boxes_2d_per_slice_interpolated_from_3d(
    mask: np.ndarray,
    n_parts: int = 3,
) -> Prompt:
    """Split the foreground into ``n_parts`` z-segments and project each segment.

    Each segment gets its own tight 3D box on the corresponding subvolume.
    The in-plane 2D boxes therefore reflect the local shape of that segment
    instead of reusing one global 3D extent.
    """
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}")

    fg_slices = np.where(mask.any(axis=(1, 2)))[0]
    if len(fg_slices) == 0:
        return Prompt()

    boxes: list[list[list[int]]] = []
    box_labels: list[int] = []

    for part_slices in np.array_split(fg_slices, n_parts):
        if len(part_slices) == 0:
            continue

        part_i_min = int(part_slices[0])
        part_i_max = int(part_slices[-1])
        part_mask = mask[part_i_min : part_i_max + 1]

        bb_min, bb_max = _bbox_nd(part_mask)
        if bb_min is None:
            continue

        _, j_min, k_min = bb_min.astype(int)
        _, j_max, k_max = bb_max.astype(int)

        for i in range(part_i_min, part_i_max + 1):
            boxes.append([[int(i), int(i)], [j_min, j_max], [k_min, k_max]])
            box_labels.append(1)

    if len(boxes) == 0:
        return Prompt()
    return Prompt(boxes=np.array(boxes, dtype=int), box_labels=np.array(box_labels, dtype=int))
