from interbench.strategies.registry import register_interactive_strategy
from interbench.strategies.base import Interactive3DSingleSlicePromptStrategyAxialError
from interbench.strategies.lasso import LassoStatic3DSingleSliceAxial
from interbench.prompts.error_regions import MixedErrorRegions
from interbench.prompts.points.point_prompts import Point2DSingleSlicePrompt


# --- Lasso Point - 3D Single Slice - Axial - Axial Error --- #
# The axial lasso (the object's cross-section on the axial slice with the most foreground), refined with points as in
# box_point__interactive__3d_single_slice__axial__axial_error: a lasso -> point trajectory that also suits models
# taking lassos on the axial slices only (µSAM2).
@register_interactive_strategy
class LassoPointInteractive3DSingleSliceAxialAxialError10Steps(
    Interactive3DSingleSlicePromptStrategyAxialError
):
    name = "lasso_point__interactive__3d_single_slice__axial__axial_error__10steps"
    required_prompt_types = {"lasso", "points"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = LassoStatic3DSingleSliceAxial
    _correction_cls = Point2DSingleSlicePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "point_labels"
