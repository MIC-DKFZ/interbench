from interbench.strategies.registry import register_interactive_strategy
from interbench.strategies.base import (
    Interactive3DPromptStrategy3DError,
    Interactive2DSliceWisePromptStrategyAxialError,
    Interactive3DSingleSlicePromptStrategyAxialError,
    Interactive3DSingleSlicePromptStrategyAllAxesError,
)
from interbench.strategies.points import (
    PointStatic3D3D,
    PointStatic3DAllAxes,
    PointStatic2DSliceWiseAxial,
)
from interbench.strategies.boxes import (
    BoxStatic3D3D,
    BoxStatic3DSingleSliceAxial,
    BoxStatic3DSingleSliceAllAxes,
    BoxStatic2DSliceWiseAxial,
)
from interbench.prompts.error_regions import MixedErrorRegions, FNErrorRegions
from interbench.prompts.points.point_prompts import Point2DSingleSlicePrompt


# --- Box Point - 3D - 3D - 3D Error --- #
@register_interactive_strategy
class BoxPointInteractive3D3D3DError10Steps(Interactive3DPromptStrategy3DError):
    name = "box_point__interactive__3d__3d__3d_error__10steps"
    required_prompt_types = {"boxes", "points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3D3D
    _correction_cls = PointStatic3D3D
    _error_cls = MixedErrorRegions.largest_error_from_3d
    label_property = "point_labels"


@register_interactive_strategy
class BoxPointInteractive3D3D3DFNError10Steps(BoxPointInteractive3D3D3DError10Steps):
    name = "box_point__interactive__3d__3d__3d_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_from_3d


# --- Box Point - 3D Single Slice - All Axes - 3D Error --- #
@register_interactive_strategy
class BoxPointInteractive3DSingleSliceAllAxes3DError10Steps(Interactive3DPromptStrategy3DError):
    name = "box_point__interactive__3d_single_slice__all_axes__3d_error__10steps"
    required_prompt_types = {"boxes", "points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3DSingleSliceAllAxes
    _correction_cls = PointStatic3DAllAxes
    _error_cls = MixedErrorRegions.largest_error_from_3d
    label_property = "point_labels"


@register_interactive_strategy
class BoxPointInteractive3DSingleSliceAllAxes3DFNError10Steps(
    BoxPointInteractive3DSingleSliceAllAxes3DError10Steps
):
    name = "box_point__interactive__3d_single_slice__all_axes__3d_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_from_3d


# --- Box Point - 3D Single Slice - Axial - Axial Error  --- #
@register_interactive_strategy
class BoxPointInteractive3DSingleSliceAxialAxialError10Steps(
    Interactive3DSingleSlicePromptStrategyAxialError
):
    name = "box_point__interactive__3d_single_slice__axial__axial_error__10steps"
    required_prompt_types = {"boxes", "points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3DSingleSliceAxial
    _correction_cls = Point2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "point_labels"


@register_interactive_strategy
class BoxPointInteractive3DSingleSliceAxialAxialFNError10Steps(
    BoxPointInteractive3DSingleSliceAxialAxialError10Steps
):
    name = "box_point__interactive__3d_single_slice__axial__axial_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice


# --- Box Point - 3D Single Slice - All Axes - All Axes Error --- #
@register_interactive_strategy
class BoxPointInteractive3DSingleSliceAllAxesAllAxesError10Steps(
    Interactive3DSingleSlicePromptStrategyAllAxesError
):
    name = "box_point__interactive__3d_single_slice__all_axes__all_axes_error__10steps"
    required_prompt_types = {"boxes", "points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3DSingleSliceAllAxes
    _correction_cls = Point2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "point_labels"


@register_interactive_strategy
class BoxPointInteractive3DSingleSliceAllAxesAllAxesFNError10Steps(
    BoxPointInteractive3DSingleSliceAllAxesAllAxesError10Steps
):
    name = "box_point__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice


# --- Box Point - 3D Single Slice - Axial box - All Axes Error --- #
# The axial box of the static box experiment, refined like the all-axes point strategy
# (point__interactive__3d__all_axes__all_axes_error): used for SAM2 Video, whose wrapper
# only takes axial boxes.
@register_interactive_strategy
class BoxPointInteractive3DSingleSliceAxialAllAxesError10Steps(
    Interactive3DSingleSlicePromptStrategyAllAxesError
):
    name = "box_point__interactive__3d_single_slice__axial__all_axes_error__10steps"
    required_prompt_types = {"boxes", "points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3DSingleSliceAxial
    _correction_cls = Point2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "point_labels"


# --- Box Point - 2D Slice Wise - Axial Error --- #
@register_interactive_strategy
class BoxPointInteractive2DSliceWiseAxialAxialError10Steps(
    Interactive2DSliceWisePromptStrategyAxialError
):
    name = "box_point__interactive__2d_slice_wise__axial__axial_error__10steps"
    required_prompt_types = {"boxes", "points"}
    prompt_dim = 2
    n_steps = 10
    _initial_cls = BoxStatic2DSliceWiseAxial
    _correction_cls = PointStatic2DSliceWiseAxial
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "point_labels"


@register_interactive_strategy
class BoxPointInteractive2DSliceWiseAxialAxialFNError10Steps(
    BoxPointInteractive2DSliceWiseAxialAxialError10Steps
):
    name = "box_point__interactive__2d_slice_wise__axial__axial_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice
