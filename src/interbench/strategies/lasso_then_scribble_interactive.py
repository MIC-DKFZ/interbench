"""Hybrid interactive strategies: initial prompt is a lasso, corrections are scribbles.

The first interaction is a filled lasso on the max-FG error slice (strong, dense
selection); every subsequent correction is a width-2 scribble on the current largest
error region.

Only the corrector differs from ``lasso__interactive__3d_single_slice`` — the initial
prompt and error-region machinery are identical, so this reuses the same all-axes error
base class and just swaps ``_correction_cls`` from ``LassoPrompt`` to ``ScribblePrompt``.
"""

from interbench.prompts.error_regions import FNErrorRegions, MixedErrorRegions
from interbench.prompts.masks.mask_prompts import ScribblePrompt
from interbench.strategies.base import Interactive3DSingleSlicePromptStrategyAllAxesError
from interbench.strategies.lasso import LassoStatic3DSingleSliceAllAxes
from interbench.strategies.registry import register_interactive_strategy


# --- Lasso (initial) -> Scribble (corrections) - 3D Single Slice - All Axes Error --- #
@register_interactive_strategy
class LassoThenScribbleInteractive3DSingleSliceAllAxesAllAxesError10Steps(
    Interactive3DSingleSlicePromptStrategyAllAxesError
):
    name = "lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps"
    required_prompt_types = {"lasso", "scribble"}
    prompt_dim = 3
    n_steps = 10
    _initial_cls = LassoStatic3DSingleSliceAllAxes
    _correction_cls = ScribblePrompt
    _error_cls = MixedErrorRegions.largest_error_per_slice
    label_property = "image_prompt_labels"


@register_interactive_strategy
class LassoThenScribbleInteractive3DSingleSliceAllAxesAllAxesFNError10Steps(
    LassoThenScribbleInteractive3DSingleSliceAllAxesAllAxesError10Steps
):
    name = "lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps"
    _error_cls = FNErrorRegions.largest_error_per_slice
