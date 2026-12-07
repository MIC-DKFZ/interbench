"""Checks that a wrapper receives only prompts it can use, instead of silently ignoring the rest."""

from __future__ import annotations

import numpy as np

from interbench.prompts.prompt_types import Prompt


def check_prompt(model, prompt: Prompt, *, negative_boxes: bool = False, multi_slice_boxes: bool = True) -> None:
    """Raise a ValueError for prompts that *model* cannot use.

    Prompt kinds outside ``model.supported_prompt_types`` always raise. The previous prediction that the runner passes
    back (``Prompt.mask``) is not a prompt and is not checked.

    Args:
        negative_boxes: the wrapper handles boxes labelled 0. Otherwise a negative box raises.
        multi_slice_boxes: the wrapper handles boxes over several slices of axis 0. Otherwise only boxes on a single
            slice are accepted.
    """
    unsupported = prompt.prompt_types - {"mask"} - set(model.supported_prompt_types)
    if unsupported:
        raise ValueError(f"{model.name} does not take {', '.join(sorted(unsupported))} prompts")
    if not prompt.has_boxes:
        return
    if not negative_boxes and prompt.box_labels is not None and np.any(np.asarray(prompt.box_labels) == 0):
        raise ValueError(f"{model.name} has no negative boxes. Use a strategy with positive boxes only.")
    boxes = np.asarray(prompt.boxes)
    if not multi_slice_boxes and np.any(boxes[:, 0, 0] != boxes[:, 0, 1]):
        raise ValueError(f"{model.name} takes 2D boxes on single axial slices, got a box over several slices.")
