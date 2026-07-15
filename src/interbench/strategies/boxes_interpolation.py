"""Box-based non-interactive interpolation strategy classes."""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from interbench.prompts.boxes import box_interpolation as bx
from interbench.prompts.prompt_types import Prompt
from interbench.strategies.base import PromptStrategy
from interbench.strategies.registry import register_static_strategy


class Box2DPerSliceInterpolatedNPartsFrom3D(PromptStrategy):
    prompt_dim = 2
    required_prompt_types = {"boxes"}
    n_parts: ClassVar[int]

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.boxes_2d_per_slice_interpolated_from_3d(gt, n_parts=type(self).n_parts)


@register_static_strategy
class BoxStatic2DPerSlice3DInterpolation1Parts(Box2DPerSliceInterpolatedNPartsFrom3D):
    name = "box__static__2d_per_slice__3d__interpolation_1parts"
    n_parts = 1


@register_static_strategy
class BoxStatic2DPerSlice3DInterpolation2Parts(Box2DPerSliceInterpolatedNPartsFrom3D):
    name = "box__static__2d_per_slice__3d__interpolation_2parts"
    n_parts = 2


@register_static_strategy
class BoxStatic2DPerSlice3DInterpolation4Parts(Box2DPerSliceInterpolatedNPartsFrom3D):
    name = "box__static__2d_per_slice__3d__interpolation_4parts"
    n_parts = 4


@register_static_strategy
class BoxStatic2DPerSlice3DInterpolation8Parts(Box2DPerSliceInterpolatedNPartsFrom3D):
    name = "box__static__2d_per_slice__3d__interpolation_8parts"
    n_parts = 8


@register_static_strategy
class BoxStatic2DPerSlice3DInterpolation16Parts(Box2DPerSliceInterpolatedNPartsFrom3D):
    name = "box__static__2d_per_slice__3d__interpolation_16parts"
    n_parts = 16


@register_static_strategy
class BoxStatic2DPerSlice3DInterpolation32Parts(Box2DPerSliceInterpolatedNPartsFrom3D):
    name = "box__static__2d_per_slice__3d__interpolation_32parts"
    n_parts = 32


@register_static_strategy
class BoxStatic2DPerSlice3DInterpolation64Parts(Box2DPerSliceInterpolatedNPartsFrom3D):
    name = "box__static__2d_per_slice__3d__interpolation_64parts"
    n_parts = 64
