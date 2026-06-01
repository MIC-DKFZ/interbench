"""Point-based non-interactive strategy classes."""

from __future__ import annotations

import numpy as np

from interbench.prompts.prompt_types import Prompt
from interbench.prompts import points as pt
from interbench.strategies.base import PromptStrategy


class Point3DCentroid(PromptStrategy):
    name = "point_3d_centroid"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.point_3d_centroid(gt)


class Points2DCentroidPerSlice(PromptStrategy):
    name = "points_2d_centroid_per_slice"
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.points_2d_centroid_per_slice(gt)


class Point3DEdtCenter(PromptStrategy):
    name = "point_3d_edt_center"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.point_3d_edt_center(gt, seed=seed)


class Points2DEdtCenterPerSlice(PromptStrategy):
    name = "points_2d_edt_center_per_slice"
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.points_2d_edt_center_per_slice(gt, seed=seed)
