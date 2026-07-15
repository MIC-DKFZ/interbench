from interbench.prompts.error_regions import FNErrorRegions, MixedErrorRegions
from interbench.prompts.masks.mask_prompts import ScribblePrompt
from interbench.strategies.base import (
    Interactive3DPromptStrategy3DError,
    Interactive3DSingleSlicePromptStrategyAllAxesError,
    Interactive3DSingleSlicePromptStrategyAxialError,
    Interactive3DSingleSlicePromptStrategyCoronalError,
    Interactive3DSingleSlicePromptStrategySagittalError,
)
from interbench.strategies.scribble import (
    ScribbleStatic3DSingleSliceAllAxes,
    ScribbleStatic3DSingleSliceAxial,
    ScribbleStatic3DSingleSliceCoronal,
    ScribbleStatic3DSingleSliceSagittal,
)
from interbench.strategies.registry import register_interactive_strategy


# --- Scribble - 3D Single Slice - 3D Error --- #
@register_interactive_strategy
class ScribbleInteractive3DSingleSliceAllAxes3DError10Steps(Interactive3DPromptStrategy3DError):
    name = "scribble__interactive__3d_single_slice__all_axes__3d_error__10steps"
    required_prompt_types = {"scribble"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = ScribbleStatic3DSingleSliceAllAxes
    _correction_cls = ScribbleStatic3DSingleSliceAllAxes
    _error_cls = MixedErrorRegions.largest_error_from_3d
    label_property = "image_prompt_labels"


@register_interactive_strategy
class ScribbleInteractive3DSingleSliceAllAxes3DFNError10Steps(
    ScribbleInteractive3DSingleSliceAllAxes3DError10Steps
):
    name = "scribble__interactive__3d_single_slice__all_axes__3d_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_from_3d


# --- Scribble - 3D Single Slice - Axial Error --- #
@register_interactive_strategy
class ScribbleInteractive3DSingleSliceAxialAxialError10Steps(
    Interactive3DSingleSlicePromptStrategyAxialError
):
    name = "scribble__interactive__3d_single_slice__axial__axial_error__10steps"
    required_prompt_types = {"scribble"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = ScribbleStatic3DSingleSliceAxial
    _correction_cls = ScribblePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "image_prompt_labels"


@register_interactive_strategy
class ScribbleInteractive3DSingleSliceAxialAxialFNError10Steps(
    ScribbleInteractive3DSingleSliceAxialAxialError10Steps
):
    name = "scribble__interactive__3d_single_slice__axial__axial_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice


# --- Scribble - 3D Single Slice - Coronal Error --- #
@register_interactive_strategy
class ScribbleInteractive3DSingleSliceCoronalCoronalError10Steps(
    Interactive3DSingleSlicePromptStrategyCoronalError
):
    name = "scribble__interactive__3d_single_slice__coronal__coronal_error__10steps"
    required_prompt_types = {"scribble"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = ScribbleStatic3DSingleSliceCoronal
    _correction_cls = ScribblePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "image_prompt_labels"


# --- Scribble - 3D Single Slice - Sagittal Error --- #
@register_interactive_strategy
class ScribbleInteractive3DSingleSliceSagittalSagittalError10Steps(
    Interactive3DSingleSlicePromptStrategySagittalError
):
    name = "scribble__interactive__3d_single_slice__sagittal__sagittal_error__10steps"
    required_prompt_types = {"scribble"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = ScribbleStatic3DSingleSliceSagittal
    _correction_cls = ScribblePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "image_prompt_labels"


# --- Scribble - 3D Single Slice - All Axes Error --- #
@register_interactive_strategy
class ScribbleInteractive3DSingleSliceAllAxesAllAxesError10Steps(
    Interactive3DSingleSlicePromptStrategyAllAxesError
):
    name = "scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps"
    required_prompt_types = {"scribble"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = ScribbleStatic3DSingleSliceAllAxes
    _correction_cls = ScribblePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "image_prompt_labels"


@register_interactive_strategy
class ScribbleInteractive3DSingleSliceAllAxesAllAxesFNError10Steps(
    ScribbleInteractive3DSingleSliceAllAxesAllAxesError10Steps
):
    name = "scribble__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice
