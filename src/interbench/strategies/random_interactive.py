"""Random interactive strategy: every interaction is a lasso, 2D box, point or scribble, picked at random.

Each interaction, the initial one included, draws its type uniformly from the four and then uses the clean
(noise-free) prompt of that type's own interactive strategy:

- lasso, box, scribble: ``*__interactive__3d_single_slice__all_axes__all_axes_error__10steps`` (largest error on
  the best slice over all three axes)
- point: ``point__interactive__3d__all_axes__3d_error__10steps`` (largest 3D error component)

The type is drawn from the seed the runner passes in (per case for the initial prompt, per step for corrections),
so runs are reproducible and every object gets its own sequence.
"""

import numpy as np

from interbench.prompts.prompt_types import Prompt
from interbench.strategies.base import InteractivePromptStrategy
from interbench.strategies.boxes_interactive import BoxInteractive3DSingleSliceAllAxesAllAxesError10Steps
from interbench.strategies.lasso_interactive import LassoInteractive3DSingleSliceAllAxesAllAxesError10Steps
from interbench.strategies.points_interactive import PointInteractive3DAllAxes3DError10Steps
from interbench.strategies.registry import register_interactive_strategy
from interbench.strategies.scribble_interactive import ScribbleInteractive3DSingleSliceAllAxesAllAxesError10Steps


# --- Random (lasso / box / point / scribble) - 3D Single Slice --- #
@register_interactive_strategy
class RandomInteractive3DSingleSliceRandom3DError10Steps(InteractivePromptStrategy):
    name = "random__interactive__3d_single_slice__random__3d_error__10steps"
    required_prompt_types = {"lasso", "boxes", "points", "scribble"}
    prompt_dim = 3
    n_steps = 10
    _type_strategies = (
        LassoInteractive3DSingleSliceAllAxesAllAxesError10Steps,
        BoxInteractive3DSingleSliceAllAxesAllAxesError10Steps,
        PointInteractive3DAllAxes3DError10Steps,
        ScribbleInteractive3DSingleSliceAllAxesAllAxesError10Steps,
    )

    def _pick(self, seed: int | None) -> InteractivePromptStrategy:
        choices = type(self)._type_strategies
        return choices[int(np.random.default_rng(seed).integers(len(choices)))]()

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return self._pick(seed).generate(gt, seed=seed)

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return self._pick(seed).generate_correction(pred, gt, seed=seed)
