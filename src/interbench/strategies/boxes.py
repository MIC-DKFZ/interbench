from interbench.prompts.boxes.box_prompts import (
    Box3DPrompt,
    Box2DSingleSlicePrompt,
    Box2DRandomAxialSlicePrompt,
    Boxes2DSliceWisePrompt,
)
from interbench.strategies.base import PromptStrategy
from interbench.prompts.prompt_types import Prompt
import numpy as np
from interbench.strategies.registry import register_static_strategy

# --- Box 3D  --- #


@register_static_strategy
class BoxStatic3D3D(PromptStrategy):
    name = "box__static__3d__3d"
    prompt_dim = 3
    required_prompt_types = {"boxes"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Box3DPrompt._generate(gt)


# --- Box 3D Single Slice --- #


@register_static_strategy
class BoxStatic3DSingleSliceAxial(PromptStrategy):
    name = "box__static__3d_single_slice__axial"
    prompt_dim = 3
    required_prompt_types = {"boxes"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Box2DSingleSlicePrompt._generate(gt, axis=0)


@register_static_strategy
class BoxStatic3DSingleSliceRandomAxial(PromptStrategy):
    """A seeded-random axial foreground slice with its tight 2D box."""

    name = "box__static__3d_single_slice__random_axial"
    prompt_dim = 3
    required_prompt_types = {"boxes"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Box2DRandomAxialSlicePrompt._generate(gt, seed=seed)


@register_static_strategy
class BoxStatic3DSingleSliceCoronal(PromptStrategy):
    name = "box__static__3d_single_slice__coronal"
    prompt_dim = 3
    required_prompt_types = {"boxes"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Box2DSingleSlicePrompt._generate(gt, axis=1)


@register_static_strategy
class BoxStatic3DSingleSliceSagittal(PromptStrategy):
    name = "box__static__3d_single_slice__sagittal"
    prompt_dim = 3
    required_prompt_types = {"boxes"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Box2DSingleSlicePrompt._generate(gt, axis=2)


@register_static_strategy
class BoxStatic3DSingleSliceAllAxes(PromptStrategy):
    name = "box__static__3d_single_slice__all_axes"
    prompt_dim = 3
    required_prompt_types = {"boxes"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Box2DSingleSlicePrompt._generate(gt, axis=None)


# --- Box 2D Slice Wise --- #


@register_static_strategy
class BoxStatic2DSliceWiseAxial(PromptStrategy):
    name = "box__static__2d_slice_wise__axial"
    prompt_dim = 2
    required_prompt_types = {"boxes"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Boxes2DSliceWisePrompt._generate(gt, axis=0)
