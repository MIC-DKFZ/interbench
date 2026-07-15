from interbench.prompts.error_regions import FNErrorRegions, MixedErrorRegions
from interbench.prompts.masks.mask_prompts import LassoPrompt
from interbench.strategies.base import (
    Interactive3DPromptStrategy3DError,
    Interactive3DSingleSlicePromptStrategyAllAxesError,
    Interactive3DSingleSlicePromptStrategyAxialError,
    Interactive3DSingleSlicePromptStrategyCoronalError,
    Interactive3DSingleSlicePromptStrategySagittalError,
)
from interbench.strategies.lasso import (
    LassoStatic3DSingleSliceAllAxes,
    LassoStatic3DSingleSliceAxial,
    LassoStatic3DSingleSliceCoronal,
    LassoStatic3DSingleSliceSagittal,
)
from interbench.strategies.registry import register_interactive_strategy


# --- Lasso - 3D Single Slice - 3D Error --- #
@register_interactive_strategy
class LassoInteractive3DSingleSliceAllAxes3DError10Steps(Interactive3DPromptStrategy3DError):
    name = "lasso__interactive__3d_single_slice__all_axes__3d_error__10steps"
    required_prompt_types = {"lasso"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = LassoStatic3DSingleSliceAllAxes
    _correction_cls = LassoStatic3DSingleSliceAllAxes
    _error_cls = MixedErrorRegions.largest_error_from_3d
    label_property = "image_prompt_labels"


@register_interactive_strategy
class LassoInteractive3DSingleSliceAllAxes3DFNError10Steps(
    LassoInteractive3DSingleSliceAllAxes3DError10Steps
):
    name = "lasso__interactive__3d_single_slice__all_axes__3d_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_from_3d


# --- Lasso - 3D Single Slice - Axial Error --- #
@register_interactive_strategy
class LassoInteractive3DSingleSliceAxialAxialError10Steps(
    Interactive3DSingleSlicePromptStrategyAxialError
):
    name = "lasso__interactive__3d_single_slice__axial__axial_error__10steps"
    required_prompt_types = {"lasso"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = LassoStatic3DSingleSliceAxial
    _correction_cls = LassoPrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "image_prompt_labels"


@register_interactive_strategy
class LassoInteractive3DSingleSliceAxialAxialFNError10Steps(
    LassoInteractive3DSingleSliceAxialAxialError10Steps
):
    name = "lasso__interactive__3d_single_slice__axial__axial_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice


# --- Lasso - 3D Single Slice - Coronal Error --- #
@register_interactive_strategy
class LassoInteractive3DSingleSliceCoronalCoronalError10Steps(
    Interactive3DSingleSlicePromptStrategyCoronalError
):
    name = "lasso__interactive__3d_single_slice__coronal__coronal_error__10steps"
    required_prompt_types = {"lasso"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = LassoStatic3DSingleSliceCoronal
    _correction_cls = LassoPrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "image_prompt_labels"


# --- Lasso - 3D Single Slice - Sagittal Error --- #
@register_interactive_strategy
class LassoInteractive3DSingleSliceSagittalSagittalError10Steps(
    Interactive3DSingleSlicePromptStrategySagittalError
):
    name = "lasso__interactive__3d_single_slice__sagittal__sagittal_error__10steps"
    required_prompt_types = {"lasso"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = LassoStatic3DSingleSliceSagittal
    _correction_cls = LassoPrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "image_prompt_labels"


# --- Lasso - 3D Single Slice - All Axes Error --- #
@register_interactive_strategy
class LassoInteractive3DSingleSliceAllAxesAllAxesError10Steps(
    Interactive3DSingleSlicePromptStrategyAllAxesError
):
    name = "lasso__interactive__3d_single_slice__all_axes__all_axes_error__10steps"
    required_prompt_types = {"lasso"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = LassoStatic3DSingleSliceAllAxes
    _correction_cls = LassoPrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "image_prompt_labels"


@register_interactive_strategy
class LassoInteractive3DSingleSliceAllAxesAllAxesFNError10Steps(
    LassoInteractive3DSingleSliceAllAxesAllAxesError10Steps
):
    name = "lasso__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice
