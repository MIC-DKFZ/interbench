"""Box-based non-interactive strategy classes."""

from __future__ import annotations

import numpy as np

from interbench.prompts.prompt_types import Prompt
from interbench.prompts import boxes as bx
from interbench.strategies.base import PromptStrategy


class Box3D(PromptStrategy):
    name = "box_3d"
    prompt_dim = 3
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.box_3d(gt, seed=seed)


class Boxes2DPerSlice(PromptStrategy):
    name = "boxes_2d_per_slice"
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.boxes_2d_per_slice(gt, seed=seed)


class Boxes2DPerSliceFrom3D(PromptStrategy):
    name = "boxes_2d_per_slice_from_3d"
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.boxes_2d_per_slice_from_3d(gt, seed=seed)


class Box2DMiddleSlice(PromptStrategy):
    name = "box_2d_middle_slice"
    prompt_dim = 3
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.box_2d_middle_slice(gt, seed=seed)


class Box2DMiddleSliceFrom3D(PromptStrategy):
    name = "box_2d_middle_slice_from_3d"
    prompt_dim = 3
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.box_2d_middle_slice_from_3d(gt, seed=seed)
