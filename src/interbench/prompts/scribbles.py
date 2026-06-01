"""Scribble prompt generation — placeholder for future implementation."""

from __future__ import annotations

import numpy as np

from interbench.prompts.prompt_types import Prompt


def scribble_from_gt(gt: np.ndarray, seed: int | None = None) -> Prompt:
    """Generate scribble prompts from a ground-truth mask.

    Not yet implemented — raises NotImplementedError.
    """
    raise NotImplementedError("Scribble prompt generation is not yet implemented.")
