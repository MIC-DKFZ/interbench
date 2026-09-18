from interbench.prompts.points.point_prompts import (
    Point3DPrompt,
    Point3DRandomPrompt,
    Point2DSingleSlicePrompt,
    Point2DSliceWisePrompt,
)
from interbench.strategies.base import PromptStrategy
from interbench.prompts.prompt_types import Prompt
import numpy as np
from interbench.strategies.registry import register_static_strategy

# --- Point 3D  --- #


@register_static_strategy
class PointStatic3D3D(PromptStrategy):
    name = "point__static__3d__3d"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Point3DPrompt._generate(gt)


@register_static_strategy
class PointStatic3DRandom(PromptStrategy):
    """One seeded random foreground point in the full 3D mask."""

    name = "point__static__3d__random"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Point3DRandomPrompt._generate(gt, seed=seed)


# --- Point 3D Single Slice --- #


@register_static_strategy
class PointStatic3DAxial(PromptStrategy):
    name = "point__static__3d__axial"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Point2DSingleSlicePrompt._generate(gt, axis=0)


@register_static_strategy
class PointStatic3DCoronal(PromptStrategy):
    name = "point__static__3d__coronal"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Point2DSingleSlicePrompt._generate(gt, axis=1)


@register_static_strategy
class PointStatic3DSagittal(PromptStrategy):
    name = "point__static__3d__sagittal"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Point2DSingleSlicePrompt._generate(gt, axis=2)


@register_static_strategy
class PointStatic3DAllAxes(PromptStrategy):
    name = "point__static__3d__all_axes"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Point2DSingleSlicePrompt._generate(gt, axis=None)


# --- Point 2D Slice Wise --- #


@register_static_strategy
class PointStatic2DSliceWiseAxial(PromptStrategy):
    name = "point__static__2d_slice_wise__axial"
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return Point2DSliceWisePrompt._generate(gt, axis=0)
