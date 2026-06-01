"""Box-based interactive refinement strategy classes."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from interbench.prompts import boxes_interactive as bx_int
from interbench.prompts.prompt_types import Prompt
from interbench.strategies.base import PromptStrategy
from interbench.strategies.boxes import (
    Box3D,
    Box2DMiddleSlice,
    Box2DMiddleSliceFrom3D,
    Boxes2DPerSlice,
    Boxes2DPerSliceFrom3D,
)


class InteractiveBox3DStrategy(PromptStrategy):
    """Interactive refinement using 3D largest-error box corrections."""

    required_prompt_types = {"boxes_3d"}
    is_interactive = True
    n_steps: ClassVar[int] = 5
    _initial_cls: ClassVar[type[PromptStrategy]]

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return self._initial_cls().generate(gt, seed)

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.largest_error_box_3d(pred, gt, seed)


class InteractiveBoxes2DPerSliceStrategy(PromptStrategy):
    """Interactive refinement using per-slice largest-error box corrections."""

    required_prompt_types = {"boxes_2d"}
    is_interactive = True
    n_steps: ClassVar[int] = 5
    _initial_cls: ClassVar[type[PromptStrategy]]

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return self._initial_cls().generate(gt, seed)

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.largest_error_boxes_2d_per_slice(pred, gt, seed)


class InteractiveBoxes2DFrom3DStrategy(InteractiveBoxes2DPerSliceStrategy):
    """Interactive refinement using projected 3D largest-error box corrections."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.largest_error_boxes_2d_per_slice_from_3d(pred, gt, seed)


class InteractiveBox2DMiddleSliceStrategy(InteractiveBoxes2DPerSliceStrategy):
    """Interactive refinement using one middle-slice largest-error box correction."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.largest_error_box_2d_middle_slice(pred, gt, seed)


class InteractiveBox2DMiddleSliceFrom3DStrategy(InteractiveBoxes2DPerSliceStrategy):
    """Middle-slice correction using the 3D largest-error in-plane extent."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.largest_error_box_2d_middle_slice_from_3d(pred, gt, seed)


class PositiveOnlyBox3DStrategy(InteractiveBox3DStrategy):
    """Interactive refinement using 3D false-negative-only box corrections."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.false_negative_box_3d(pred, gt, seed)


class PositiveOnlyBoxes2DPerSliceStrategy(InteractiveBoxes2DPerSliceStrategy):
    """Interactive refinement using per-slice false-negative-only box corrections."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.false_negative_boxes_2d_per_slice(pred, gt, seed)


class PositiveOnlyBoxes2DFrom3DStrategy(InteractiveBoxes2DFrom3DStrategy):
    """Projected 3D false-negative-only correction as 2D boxes."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.false_negative_boxes_2d_per_slice_from_3d(pred, gt, seed)


class PositiveOnlyBox2DMiddleSliceStrategy(InteractiveBox2DMiddleSliceStrategy):
    """Middle-slice false-negative-only box correction."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.false_negative_box_2d_middle_slice(pred, gt, seed)


class PositiveOnlyBox2DMiddleSliceFrom3DStrategy(InteractiveBox2DMiddleSliceFrom3DStrategy):
    """Middle-slice false-negative-only correction using the 3D FN extent."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return bx_int.false_negative_box_2d_middle_slice_from_3d(pred, gt, seed)


class Box3DInteractive5steps(InteractiveBox3DStrategy):
    name = "box_3d_interactive_5steps"
    prompt_dim = 3
    _initial_cls = Box3D
    n_steps = 5


class Boxes2DPerSliceInteractive5steps(InteractiveBoxes2DPerSliceStrategy):
    name = "boxes_2d_per_slice_interactive_5steps"
    prompt_dim = 2
    _initial_cls = Boxes2DPerSlice
    n_steps = 5


class Boxes2DPerSliceFrom3DInteractive5steps(InteractiveBoxes2DFrom3DStrategy):
    name = "boxes_2d_per_slice_from_3d_interactive_5steps"
    prompt_dim = 2
    _initial_cls = Boxes2DPerSliceFrom3D
    n_steps = 5


class Box2DMiddleSliceInteractive5steps(InteractiveBox2DMiddleSliceStrategy):
    name = "box_2d_middle_slice_interactive_5steps"
    prompt_dim = 3
    _initial_cls = Box2DMiddleSlice
    n_steps = 5


class Box2DMiddleSliceFrom3DInteractive5steps(InteractiveBox2DMiddleSliceFrom3DStrategy):
    name = "box_2d_middle_slice_from_3d_interactive_5steps"
    prompt_dim = 3
    _initial_cls = Box2DMiddleSliceFrom3D
    n_steps = 5


class Box3DPositiveInteractive5steps(PositiveOnlyBox3DStrategy):
    name = "box_3d_interactive_positiveonly_5steps"
    prompt_dim = 3
    _initial_cls = Box3D
    n_steps = 5


class Boxes2DPerSlicePositiveInteractive5steps(PositiveOnlyBoxes2DPerSliceStrategy):
    name = "boxes_2d_per_slice_interactive_positiveonly_5steps"
    prompt_dim = 2
    _initial_cls = Boxes2DPerSlice
    n_steps = 5


class Boxes2DPerSliceFrom3DPositiveInteractive5steps(PositiveOnlyBoxes2DFrom3DStrategy):
    name = "boxes_2d_per_slice_from_3d_interactive_positiveonly_5steps"
    prompt_dim = 2
    _initial_cls = Boxes2DPerSliceFrom3D
    n_steps = 5


class Box2DMiddleSlicePositiveInteractive5steps(PositiveOnlyBox2DMiddleSliceStrategy):
    name = "box_2d_middle_slice_interactive_positiveonly_5steps"
    prompt_dim = 3
    _initial_cls = Box2DMiddleSlice
    n_steps = 5


class Box2DMiddleSliceFrom3DPositiveInteractive5steps(
    PositiveOnlyBox2DMiddleSliceFrom3DStrategy
):
    name = "box_2d_middle_slice_from_3d_interactive_positiveonly_5steps"
    prompt_dim = 3
    _initial_cls = Box2DMiddleSliceFrom3D
    n_steps = 5
