"""Box-based non-interactive perturb strategy classes."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from interbench.prompts import boxes as bx
from interbench.prompts.prompt_types import Prompt
from interbench.strategies.base import PromptStrategy

PERTURB_RANGE = {
    "none": None,
    "low": (0.01, 0.05),
    "medium": (0.05, 0.1),
    "high": (0.1, 0.2),
}


class _BoxPerturbedStrategyBase(PromptStrategy):
    perturb_key: ClassVar[str]

    def _perturb_range(self):
        return PERTURB_RANGE[self.perturb_key]


class _Box3DPerturbedBase(_BoxPerturbedStrategyBase):
    prompt_dim = 3
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.box_3d(gt, perturb_range=self._perturb_range(), seed=seed)


class Box3DPerturbedLow(_Box3DPerturbedBase):
    name = "box_3d_perturbed_low"
    perturb_key = "low"


class Box3DPerturbedMedium(_Box3DPerturbedBase):
    name = "box_3d_perturbed_medium"
    perturb_key = "medium"


class Box3DPerturbedHigh(_Box3DPerturbedBase):
    name = "box_3d_perturbed_high"
    perturb_key = "high"


class _Boxes2DPerSlicePerturbedBase(_BoxPerturbedStrategyBase):
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.boxes_2d_per_slice(gt, perturb_range=self._perturb_range(), seed=seed)


class Boxes2DPerSlicePerturbedLow(_Boxes2DPerSlicePerturbedBase):
    name = "boxes_2d_per_slice_perturbed_low"
    perturb_key = "low"


class Boxes2DPerSlicePerturbedMedium(_Boxes2DPerSlicePerturbedBase):
    name = "boxes_2d_per_slice_perturbed_medium"
    perturb_key = "medium"


class Boxes2DPerSlicePerturbedHigh(_Boxes2DPerSlicePerturbedBase):
    name = "boxes_2d_per_slice_perturbed_high"
    perturb_key = "high"


class _Boxes2DPerSliceFrom3DPerturbedBase(_BoxPerturbedStrategyBase):
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.boxes_2d_per_slice_from_3d(gt, perturb_range=self._perturb_range(), seed=seed)


class Boxes2DPerSliceFrom3DPerturbedLow(_Boxes2DPerSliceFrom3DPerturbedBase):
    name = "boxes_2d_per_slice_from_3d_perturbed_low"
    perturb_key = "low"


class Boxes2DPerSliceFrom3DPerturbedMedium(_Boxes2DPerSliceFrom3DPerturbedBase):
    name = "boxes_2d_per_slice_from_3d_perturbed_medium"
    perturb_key = "medium"


class Boxes2DPerSliceFrom3DPerturbedHigh(_Boxes2DPerSliceFrom3DPerturbedBase):
    name = "boxes_2d_per_slice_from_3d_perturbed_high"
    perturb_key = "high"


class _Box2DMiddleSlicePerturbedBase(_BoxPerturbedStrategyBase):
    prompt_dim = 3
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.box_2d_middle_slice(gt, perturb_range=self._perturb_range(), seed=seed)


class Box2DMiddleSlicePerturbedLow(_Box2DMiddleSlicePerturbedBase):
    name = "box_2d_middle_slice_perturbed_low"
    perturb_key = "low"


class Box2DMiddleSlicePerturbedMedium(_Box2DMiddleSlicePerturbedBase):
    name = "box_2d_middle_slice_perturbed_medium"
    perturb_key = "medium"


class Box2DMiddleSlicePerturbedHigh(_Box2DMiddleSlicePerturbedBase):
    name = "box_2d_middle_slice_perturbed_high"
    perturb_key = "high"


class _Box2DMiddleSliceFrom3DPerturbedBase(_BoxPerturbedStrategyBase):
    prompt_dim = 3
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.box_2d_middle_slice_from_3d(gt, perturb_range=self._perturb_range(), seed=seed)


class Box2DMiddleSliceFrom3DPerturbedLow(_Box2DMiddleSliceFrom3DPerturbedBase):
    name = "box_2d_middle_slice_from_3d_perturbed_low"
    perturb_key = "low"


class Box2DMiddleSliceFrom3DPerturbedMedium(_Box2DMiddleSliceFrom3DPerturbedBase):
    name = "box_2d_middle_slice_from_3d_perturbed_medium"
    perturb_key = "medium"


class Box2DMiddleSliceFrom3DPerturbedHigh(_Box2DMiddleSliceFrom3DPerturbedBase):
    name = "box_2d_middle_slice_from_3d_perturbed_high"
    perturb_key = "high"
