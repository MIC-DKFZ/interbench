"""Base classes for prompt generation strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np

from interbench.prompts.prompt_types import Prompt


class PromptStrategy(ABC):
    """Base class for prompt generation strategies."""

    name: ClassVar[str]
    prompt_dim: ClassVar[int]  # 2 or 3
    required_prompt_types: ClassVar[set[str]]  # e.g. {"points"}, {"boxes_2d"}
    is_interactive: ClassVar[bool] = False

    @abstractmethod
    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        """Generate a ``Prompt`` from a binary ground-truth mask."""
        ...
