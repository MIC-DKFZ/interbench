"""Low-level lasso/scribble prompt generators (mirror ``points/`` and ``boxes/``).

Both pick a single axis-aligned slice of a binary region (the slice with the most
foreground voxels) and turn it into an image prompt:

* **Lasso** — the filled 2D region on that slice (a "perfect" selection of the ROI).
* **Scribble** — the width-2 skeleton (centerline) of that 2D region.
"""

from __future__ import annotations

import numpy as np

from interbench.prompts.masks.mask_utils import (
    extract_slice_roi,
    make_image_prompt,
    roi_to_scribble,
)
from interbench.prompts.prompt_types import Prompt
from interbench.prompts.slice_utils import MaxFGSlicer


def _resolve_axis_slice(
    mask: np.ndarray, axis: int | None, slice: int | None
) -> tuple[int | None, int | None]:
    if axis is None:
        axis, slice = MaxFGSlicer.get_slice_axis(mask)
    elif slice is None:
        slice = MaxFGSlicer.get_slice(mask, axis)
    return axis, slice


class LassoPrompt:
    @staticmethod
    def _generate(
        mask: np.ndarray,
        axis: int | None = None,
        slice: int | None = None,
    ) -> Prompt:
        axis, slice = _resolve_axis_slice(mask, axis, slice)
        if slice is None:
            return Prompt()

        roi = extract_slice_roi(mask, axis=axis, slice=slice)
        if roi is None:
            return Prompt()
        roi2d, min2d, _ = roi

        image_prompt = make_image_prompt(roi2d, axis=axis, slice=slice, min2d=min2d, kind="lasso")
        return Prompt(
            image_prompts=[image_prompt],
            image_prompt_labels=np.array([1], dtype=np.int8),
        )


class ScribblePrompt:
    @staticmethod
    def _generate(
        mask: np.ndarray,
        axis: int | None = None,
        slice: int | None = None,
    ) -> Prompt:
        axis, slice = _resolve_axis_slice(mask, axis, slice)
        if slice is None:
            return Prompt()

        roi = extract_slice_roi(mask, axis=axis, slice=slice)
        if roi is None:
            return Prompt()
        roi2d, min2d, _ = roi

        scribble2d = roi_to_scribble(roi2d)
        if not np.any(scribble2d):
            return Prompt()

        image_prompt = make_image_prompt(
            scribble2d, axis=axis, slice=slice, min2d=min2d, kind="scribble"
        )
        return Prompt(
            image_prompts=[image_prompt],
            image_prompt_labels=np.array([1], dtype=np.int8),
        )
