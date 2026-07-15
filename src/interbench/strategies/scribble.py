import numpy as np

from interbench.prompts.masks.mask_prompts import ScribblePrompt
from interbench.prompts.prompt_types import Prompt
from interbench.strategies.base import PromptStrategy
from interbench.strategies.registry import register_static_strategy

# --- Scribble 3D Single Slice --- #


@register_static_strategy
class ScribbleStatic3DSingleSliceAxial(PromptStrategy):
    name = "scribble__static__3d_single_slice__axial"
    prompt_dim = 3
    required_prompt_types = {"scribble"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return ScribblePrompt._generate(gt, axis=0)


@register_static_strategy
class ScribbleStatic3DSingleSliceCoronal(PromptStrategy):
    name = "scribble__static__3d_single_slice__coronal"
    prompt_dim = 3
    required_prompt_types = {"scribble"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return ScribblePrompt._generate(gt, axis=1)


@register_static_strategy
class ScribbleStatic3DSingleSliceSagittal(PromptStrategy):
    name = "scribble__static__3d_single_slice__sagittal"
    prompt_dim = 3
    required_prompt_types = {"scribble"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return ScribblePrompt._generate(gt, axis=2)


@register_static_strategy
class ScribbleStatic3DSingleSliceAllAxes(PromptStrategy):
    name = "scribble__static__3d_single_slice__all_axes"
    prompt_dim = 3
    required_prompt_types = {"scribble"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return ScribblePrompt._generate(gt, axis=None)
