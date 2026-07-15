"""Base classes for prompt generation strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Callable, Protocol

import numpy as np

from interbench.prompts.prompt_types import Prompt
from interbench.prompts.slice_utils import MaxFGSlicer


class PromptStrategy(ABC):
    """Base class for prompt generation strategies."""

    name: ClassVar[str]
    prompt_dim: ClassVar[int]  # 2 or 3
    required_prompt_types: ClassVar[set[str]]  # e.g. {"points"}, {"boxes"}
    is_interactive: ClassVar[bool] = False

    @abstractmethod
    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        """Generate a ``Prompt`` from a binary ground-truth mask."""
        ...


class InteractivePromptStrategy(PromptStrategy, ABC):
    is_interactive: ClassVar[bool] = True
    n_steps: ClassVar[int]
    _initial_cls: ClassVar[type[PromptStrategy]]
    _correction_cls: ClassVar[type[PromptStrategy | Protocol]]
    _error_cls: ClassVar[Callable]
    label_property: ClassVar[str]  # point_labels, box_labels or image_prompt_labels

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return self._initial_cls().generate(gt, seed=seed)

    @abstractmethod
    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt: ...


# --- Interactive - 3D - 3D Error --- #
class Interactive3DPromptStrategy3DError(InteractivePromptStrategy):

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        error_reg, label = type(self)._error_cls(pred, gt)
        prompt = type(self)._correction_cls().generate(error_reg, seed=seed)
        if label is None:
            return Prompt()

        label_property = type(self).label_property
        if getattr(prompt, label_property) is not None:
            setattr(prompt, label_property, np.array([label]))

        return prompt


# --- Interactive - 3D - All Error Voxels --- #
class Interactive3DPromptStrategyAllErrors(InteractivePromptStrategy):
    """Correct from the full error mask instead of one connected component.

    The prompt is drawn over every wrongly predicted voxel, so its label follows
    the voxel that was picked: a missed voxel becomes a positive prompt, a
    hallucinated one a negative prompt.
    """

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        error_reg = type(self)._error_cls(pred, gt)
        if not np.any(error_reg):
            return Prompt()

        prompt = type(self)._correction_cls().generate(error_reg, seed=seed)

        label_property = type(self).label_property
        if getattr(prompt, label_property) is not None and prompt.points is not None:
            labels = np.array([int(gt[tuple(point)]) for point in prompt.points], dtype=np.int8)
            setattr(prompt, label_property, labels)
        return prompt


# --- Interactive - 3D Single Slice - Axial Error--- #
class Interactive3DSingleSlicePromptStrategyOneAxisError(InteractivePromptStrategy):
    axis: ClassVar[int]

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        error_reg, labels = type(self)._error_cls(pred, gt, axis=type(self).axis)
        slice = MaxFGSlicer.get_slice(error_reg, axis=type(self).axis)

        if slice is None:
            return Prompt()

        prompt = self._correction_cls()._generate(error_reg, slice=slice, axis=type(self).axis)
        label = labels[slice]

        label_property = type(self).label_property
        if getattr(prompt, label_property) is not None:
            setattr(prompt, label_property, np.array([label]))
        return prompt


class Interactive3DSingleSlicePromptStrategyAxialError(
    Interactive3DSingleSlicePromptStrategyOneAxisError
):
    axis = 0


class Interactive3DSingleSlicePromptStrategyCoronalError(
    Interactive3DSingleSlicePromptStrategyOneAxisError
):
    axis = 1


class Interactive3DSingleSlicePromptStrategySagittalError(
    Interactive3DSingleSlicePromptStrategyOneAxisError
):
    axis = 2


# --- Interactive - 3D Single Slice - All Axis Error--- #
class Interactive3DSingleSlicePromptStrategyAllAxesError(InteractivePromptStrategy):

    # Point2DSingleSlicePrompt._generate(gt, axis=axis, slice=slice)
    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:

        best_axis = 0
        best_slice = 0
        best_count = -1
        best_error_reg = None
        best_labels = None

        for axis in range(3):
            error_reg, labels = type(self)._error_cls(pred, gt, axis=axis)
            slice, count = MaxFGSlicer.get_slice(error_reg, axis=axis, return_count=True)
            if count > best_count:
                best_count = count
                best_axis = axis
                best_slice = slice
                best_error_reg = error_reg
                best_labels = labels

        if best_count <= 0:
            return Prompt()

        prompt = self._correction_cls()._generate(best_error_reg, slice=best_slice, axis=best_axis)
        label = best_labels[best_slice]

        label_property = type(self).label_property
        if getattr(prompt, label_property) is not None:
            setattr(prompt, label_property, np.array([label]))

        return prompt


# --- Interactive - 2D Slice Wise - Axial Error --- #
class Interactive2DSliceWisePromptStrategyAxialError(InteractivePromptStrategy):

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        error_reg, labels = type(self)._error_cls(pred, gt, axis=0)
        prompt = self._correction_cls().generate(error_reg, seed=seed)

        label_property = type(self).label_property
        if getattr(prompt, label_property) is not None:
            labels = [label for sl, label in zip(error_reg, labels) if np.any(sl)]
            setattr(prompt, label_property, np.array(labels))
        return prompt
