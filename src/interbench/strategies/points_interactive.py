from __future__ import annotations

from typing import ClassVar

import numpy as np

from interbench.prompts.prompt_types import Prompt
from interbench.prompts import points_interactive as pt
from interbench.strategies.base import PromptStrategy
from interbench.strategies.points import (
    Point3DEdtCenter,
    Points2DEdtCenterPerSlice,
    Points2DCentroidPerSlice,
    Point3DCentroid,
)


class InteractivePointStrategy(PromptStrategy):
    """Base for interactive refinement strategies (point prompts only).

    Subclasses set ``_initial_cls`` (a static PromptStrategy class) and
    ``n_steps``.  The runner calls ``generate()`` for step 0 and
    ``generate_correction()`` for steps 1..n_steps.
    """

    required_prompt_types = {"points"}
    is_interactive = True
    n_steps: ClassVar[int] = 5
    _initial_cls: ClassVar[type[PromptStrategy]]

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        """Initial prompt (step 0)."""
        return self._initial_cls().generate(gt, seed)

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        """Corrective prompt: one random misclassified voxel."""
        return pt.sample_misclassified_point(pred, gt, seed)


class InteractivePerSlicePointStrategy(InteractivePointStrategy):
    """Interactive strategy that issues one corrective point per active slice."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return pt.sample_misclassified_point_per_slice(pred, gt, seed)


class PositiveOnlyInteractiveStrategy(InteractivePointStrategy):
    """Interactive strategy that only adds positive corrective points."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return pt.sample_false_negative_point(pred, gt, seed)


class PositiveOnlyPerSliceInteractiveStrategy(InteractivePerSlicePointStrategy):
    """Per-slice variant: one positive-only corrective point per active slice."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return pt.sample_false_negative_point_per_slice(pred, gt, seed)


####################


class Point3DCentroidInteractive5steps(InteractivePointStrategy):
    name = "point_3d_centroid_interactive_5steps"
    prompt_dim = 3
    _initial_cls = Point3DCentroid
    n_steps = 5


class Points2DCentroidPerSliceInteractive5steps(InteractivePerSlicePointStrategy):
    name = "points_2d_centroid_per_slice_interactive_5steps"
    prompt_dim = 2
    _initial_cls = Points2DCentroidPerSlice
    n_steps = 5


class Point3DEdtCenterInteractive5steps(InteractivePointStrategy):
    name = "point_3d_edt_center_interactive_5steps"
    prompt_dim = 3
    _initial_cls = Point3DEdtCenter
    n_steps = 5


class Points2DEdtCenterPerSliceInteractive5steps(InteractivePerSlicePointStrategy):
    name = "points_2d_edt_center_per_slice_interactive_5steps"
    prompt_dim = 2
    _initial_cls = Points2DEdtCenterPerSlice
    n_steps = 5


################################
class Point3DCentroidPositiveInteractive5steps(PositiveOnlyInteractiveStrategy):
    name = "point_3d_centroid_interactive_positiveonly_5steps"
    prompt_dim = 3
    _initial_cls = Point3DCentroid
    n_steps = 5


class Points2DCentroidPerSlicePositiveInteractive5steps(PositiveOnlyPerSliceInteractiveStrategy):
    name = "points_2d_centroid_per_slice_interactive_positiveonly_5steps"
    prompt_dim = 2
    _initial_cls = Points2DCentroidPerSlice
    n_steps = 5


class Point3DEdtCenterPositiveInteractive5steps(PositiveOnlyInteractiveStrategy):
    name = "point_3d_edt_center_interactive_positiveonly_5steps"
    prompt_dim = 3
    _initial_cls = Point3DEdtCenter
    n_steps = 5


class Points2DEdtCenterPerSlicePositiveInteractive5steps(PositiveOnlyPerSliceInteractiveStrategy):
    name = "points_2d_edt_center_per_slice_interactive_positiveonly_5steps"
    prompt_dim = 2
    _initial_cls = Points2DEdtCenterPerSlice
    n_steps = 5
