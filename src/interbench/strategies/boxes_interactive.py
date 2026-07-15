from interbench.strategies import BoxStatic3DSingleSliceSagittal
from interbench.strategies.registry import register_interactive_strategy
from interbench.strategies.base import (
    Interactive3DPromptStrategy3DError,
    Interactive2DSliceWisePromptStrategyAxialError,
    Interactive3DSingleSlicePromptStrategyAxialError,
    Interactive3DSingleSlicePromptStrategyAllAxesError,
    Interactive3DSingleSlicePromptStrategyCoronalError,
    Interactive3DSingleSlicePromptStrategySagittalError,
)
from interbench.strategies.boxes import (
    BoxStatic3D3D,
    BoxStatic3DSingleSliceAxial,
    BoxStatic3DSingleSliceAllAxes,
    BoxStatic2DSliceWiseAxial,
    BoxStatic3DSingleSliceCoronal,
)
from interbench.prompts.error_regions import MixedErrorRegions, FNErrorRegions
from interbench.prompts.boxes.box_prompts import Box2DSingleSlicePrompt


# --- Box - 3D - 3D Error --- #
@register_interactive_strategy
class BoxInteractive3D3D3DError10Steps(Interactive3DPromptStrategy3DError):
    name = "box__interactive__3d__3d__3d_error__10steps"
    required_prompt_types = {"boxes"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3D3D
    _correction_cls = BoxStatic3D3D
    _error_cls = MixedErrorRegions.largest_error_from_3d
    label_property = "box_labels"


@register_interactive_strategy
class BoxInteractive3D3D3DFNError10Steps(BoxInteractive3D3D3DError10Steps):
    name = "box__interactive__3d__3d__3d_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_from_3d


# --- Box - 3D Single Slice - 3D Error --- #
@register_interactive_strategy
class BoxInteractive3DSingleSliceAllAxes3DError10Steps(Interactive3DPromptStrategy3DError):
    name = "box__interactive__3d_single_slice__all_axes__3d_error__10steps"
    required_prompt_types = {"boxes"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3DSingleSliceAllAxes
    _correction_cls = BoxStatic3DSingleSliceAllAxes
    _error_cls = MixedErrorRegions.largest_error_from_3d
    label_property = "box_labels"


@register_interactive_strategy
class BoxInteractive3DSingleSliceAllAxes3DFNError10Steps(
    BoxInteractive3DSingleSliceAllAxes3DError10Steps
):
    name = "box__interactive__3d_single_slice__all_axes__3d_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_from_3d


# --- Box - 3D Single Slice - Axial Error --- #
@register_interactive_strategy
class BoxInteractive3DSingleSliceAxialAxialError10Steps(
    Interactive3DSingleSlicePromptStrategyAxialError
):
    name = "box__interactive__3d_single_slice__axial__axial_error__10steps"
    required_prompt_types = {"boxes"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3DSingleSliceAxial
    _correction_cls = Box2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "box_labels"


@register_interactive_strategy
class BoxInteractive3DSingleSliceAxialAxialFNError10Steps(
    BoxInteractive3DSingleSliceAxialAxialError10Steps
):
    name = "box__interactive__3d_single_slice__axial__axial_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice


# --- Box - 3D Single Slice - Coronal Error --- #
@register_interactive_strategy
class BoxInteractive3DSingleSliceAxialAxialError10Steps(
    Interactive3DSingleSlicePromptStrategyCoronalError
):
    name = "box__interactive__3d_single_slice__coronal__coronal_error__10steps"
    required_prompt_types = {"boxes"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3DSingleSliceCoronal
    _correction_cls = Box2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "box_labels"


# --- Box - 3D Single Slice - Coronal Error --- #
@register_interactive_strategy
class BoxInteractive3DSingleSliceAxialAxialError10Steps(
    Interactive3DSingleSlicePromptStrategySagittalError
):
    name = "box__interactive__3d_single_slice__sagittal__sagittal_error__10steps"
    required_prompt_types = {"boxes"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3DSingleSliceSagittal
    _correction_cls = Box2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "box_labels"


# --- Box - 3D Single Slice - All Axes Error --- #
@register_interactive_strategy
class BoxInteractive3DSingleSliceAllAxesAllAxesError10Steps(
    Interactive3DSingleSlicePromptStrategyAllAxesError
):
    name = "box__interactive__3d_single_slice__all_axes__all_axes_error__10steps"
    required_prompt_types = {"boxes"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = BoxStatic3DSingleSliceAllAxes
    _correction_cls = Box2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "box_labels"


@register_interactive_strategy
class BoxInteractive3DSingleSliceAllAxesAllAxesFNError10Steps(
    BoxInteractive3DSingleSliceAllAxesAllAxesError10Steps
):
    name = "box__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice


# --- Box - 2D Slice Wise - Axial Error --- #
@register_interactive_strategy
class BoxInteractive2DSliceWiseAxialAxialError10Steps(
    Interactive2DSliceWisePromptStrategyAxialError
):
    name = "box__interactive__2d_slice_wise__axial__axial_error__10steps"
    required_prompt_types = {"boxes"}
    prompt_dim = 2
    n_steps = 10
    _initial_cls = BoxStatic2DSliceWiseAxial
    _correction_cls = BoxStatic2DSliceWiseAxial
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "box_labels"


@register_interactive_strategy
class BoxInteractive2DSliceWiseAxialAxialFNError10Steps(
    BoxInteractive2DSliceWiseAxialAxialError10Steps
):
    name = "box__interactive__2d_slice_wise__axial__axial_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice
