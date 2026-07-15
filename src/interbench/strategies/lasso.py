import numpy as np

from interbench.prompts.masks.mask_prompts import LassoPrompt
from interbench.prompts.prompt_types import Prompt
from interbench.strategies.base import PromptStrategy
from interbench.strategies.registry import register_static_strategy

# --- Lasso 3D Single Slice --- #


@register_static_strategy
class LassoStatic3DSingleSliceAxial(PromptStrategy):
    name = "lasso__static__3d_single_slice__axial"
    prompt_dim = 3
    required_prompt_types = {"lasso"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return LassoPrompt._generate(gt, axis=0)


@register_static_strategy
class LassoStatic3DSingleSliceCoronal(PromptStrategy):
    name = "lasso__static__3d_single_slice__coronal"
    prompt_dim = 3
    required_prompt_types = {"lasso"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return LassoPrompt._generate(gt, axis=1)


@register_static_strategy
class LassoStatic3DSingleSliceSagittal(PromptStrategy):
    name = "lasso__static__3d_single_slice__sagittal"
    prompt_dim = 3
    required_prompt_types = {"lasso"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return LassoPrompt._generate(gt, axis=2)


@register_static_strategy
class LassoStatic3DSingleSliceAllAxes(PromptStrategy):
    name = "lasso__static__3d_single_slice__all_axes"
    prompt_dim = 3
    required_prompt_types = {"lasso"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return LassoPrompt._generate(gt, axis=None)
