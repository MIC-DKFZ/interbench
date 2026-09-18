from interbench.strategies.registry import register_interactive_strategy
from interbench.strategies.base import (
    Interactive3DPromptStrategy3DError,
    Interactive3DPromptStrategyAllErrors,
    Interactive2DSliceWisePromptStrategyAxialError,
    Interactive3DSingleSlicePromptStrategyAxialError,
    Interactive3DSingleSlicePromptStrategyAllAxesError,
)
from interbench.strategies.points import (
    PointStatic3D3D,
    PointStatic3DAxial,
    PointStatic3DAllAxes,
    PointStatic3DRandom,
    PointStatic2DSliceWiseAxial,
)
from interbench.prompts.error_regions import MixedErrorRegions, FNErrorRegions
from interbench.prompts.points.point_prompts import Point2DSingleSlicePrompt


# --- Point - 3D - 3D Error --- #
@register_interactive_strategy
class PointInteractive3D3D3DError10Steps(Interactive3DPromptStrategy3DError):
    name = "point__interactive__3d__3d__3d_error__10steps"
    required_prompt_types = {"points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = PointStatic3D3D
    _correction_cls = PointStatic3D3D
    _error_cls = MixedErrorRegions.largest_error_from_3d
    label_property = "point_labels"


@register_interactive_strategy
class PointInteractive3D3D3DFNError10Steps(PointInteractive3D3D3DError10Steps):
    name = "point__interactive__3d__3d__3d_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_from_3d


# --- Point - 3D Random - All Error Voxels --- #
@register_interactive_strategy
class PointInteractive3DRandom3DError10Steps(Interactive3DPromptStrategyAllErrors):
    """Random initial 3D point, corrected by a random point out of all error voxels."""

    name = "point__interactive__3d__random__3d_error__10steps"
    required_prompt_types = {"points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = PointStatic3DRandom
    _correction_cls = PointStatic3DRandom
    _error_cls = MixedErrorRegions.all_errors_from_3d
    label_property = "point_labels"


@register_interactive_strategy
class PointInteractive3DRandom3DFNError10Steps(PointInteractive3DRandom3DError10Steps):
    name = "point__interactive__3d__random__3d_fn_error__10steps"
    _error_cls = FNErrorRegions.all_errors_from_3d


# --- Point - 3D Single Slice - 3D Error --- #
@register_interactive_strategy
class PointInteractive3DAllAxes3DError10Steps(Interactive3DPromptStrategy3DError):
    name = "point__interactive__3d__all_axes__3d_error__10steps"
    required_prompt_types = {"points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = PointStatic3DAllAxes
    _correction_cls = PointStatic3DAllAxes
    _error_cls = MixedErrorRegions.largest_error_from_3d
    label_property = "point_labels"


@register_interactive_strategy
class PointInteractive3DAllAxes3DFNError10Steps(PointInteractive3DAllAxes3DError10Steps):
    name = "point__interactive__3d__all_axes__3d_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_from_3d


# --- Point - 3D Single Slice - Axial Error --- #
@register_interactive_strategy
class PointInteractive3DAxialAxialError10Steps(Interactive3DSingleSlicePromptStrategyAxialError):
    name = "point__interactive__3d__axial__axial_error__10steps"
    required_prompt_types = {"points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = PointStatic3DAxial
    _correction_cls = Point2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "point_labels"


@register_interactive_strategy
class PointInteractive3DAxialAxialFNError10Steps(PointInteractive3DAxialAxialError10Steps):
    name = "point__interactive__3d__axial__axial_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice


# --- Point - 3D Single Slice - All Axes Error --- #
@register_interactive_strategy
class PointInteractive3DAllAxesAllAxesError10Steps(Interactive3DSingleSlicePromptStrategyAllAxesError):
    name = "point__interactive__3d__all_axes__all_axes_error__10steps"
    required_prompt_types = {"points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = PointStatic3DAllAxes
    _correction_cls = Point2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "point_labels"


@register_interactive_strategy
class PointInteractive3DAllAxesAllAxesFNError10Steps(PointInteractive3DAllAxesAllAxesError10Steps):
    name = "point__interactive__3d__all_axes__all_axes_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice


# --- Point - 2D Slice Wise - Axial Error --- #
@register_interactive_strategy
class PointInteractive2DSliceWiseAxialAxialError10Steps(Interactive2DSliceWisePromptStrategyAxialError):
    name = "point__interactive__2d_slice_wise__axial__axial_error__10steps"
    required_prompt_types = {"points"}
    prompt_dim = 2
    n_steps = 10
    _initial_cls = PointStatic2DSliceWiseAxial
    _correction_cls = PointStatic2DSliceWiseAxial
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "point_labels"


@register_interactive_strategy
class PointInteractive2DSliceWiseAxialAxialFNError10Steps(PointInteractive2DSliceWiseAxialAxialError10Steps):
    name = "point__interactive__2d_slice_wise__axial__axial_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice
