"""Point-based non-interactive strategy classes."""

from __future__ import annotations

import numpy as np

from interbench.prompts.prompt_types import Prompt
from interbench.prompts import points as pt
from interbench.strategies.base import PromptStrategy

PERTURB_RANGE = {
    "none": None,
    # "low": (0.01, 0.05),
    # "medium": (0.05, 0.1),
    # "high": (0.1, 0.2),
    "low": (0.03, 0.1),
    "medium": (0.1, 0.3),
    "high": (0.3, 0.5),
}


class Point3DEdtCenterPerturbedLow(PromptStrategy):
    name = "point_3d_edt_center_perturbed_low"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.point_3d_edt_center(gt, seed=seed, perturb_range=PERTURB_RANGE["low"])


class Point3DEdtCenterPerturbedMedium(PromptStrategy):
    name = "point_3d_edt_center_perturbed_medium"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.point_3d_edt_center(gt, seed=seed, perturb_range=PERTURB_RANGE["medium"])


class Point3DEdtCenterPerturbedHigh(PromptStrategy):
    name = "point_3d_edt_center_perturbed_high"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.point_3d_edt_center(gt, seed=seed, perturb_range=PERTURB_RANGE["high"])


class Points2DEdtCenterPerSlicePerturbedLow(PromptStrategy):
    name = "points_2d_edt_center_per_slice_perturbed_low"
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.points_2d_edt_center_per_slice(gt, seed=seed, perturb_range=PERTURB_RANGE["low"])


class Points2DEdtCenterPerSlicePerturbedMedium(PromptStrategy):
    name = "points_2d_edt_center_per_slice_perturbed_medium"
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.points_2d_edt_center_per_slice(gt, seed=seed, perturb_range=PERTURB_RANGE["medium"])


class Points2DEdtCenterPerSlicePerturbedHigh(PromptStrategy):
    name = "points_2d_edt_center_per_slice_perturbed_high"
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.points_2d_edt_center_per_slice(gt, seed=seed, perturb_range=PERTURB_RANGE["high"])
