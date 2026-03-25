"""Prompt strategy registry — maps strategy names to generation functions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np

from interbench.prompts.types import Prompt
from interbench.prompts import points as pt
from interbench.prompts import boxes as bx


class PromptStrategy(ABC):
    """Base class for prompt generation strategies."""

    name: ClassVar[str]
    prompt_dim: ClassVar[int]  # 2 or 3
    required_prompt_types: ClassVar[set[str]]  # e.g. {"points"}, {"boxes_2d"}
    is_interactive: ClassVar[bool] = False

    @abstractmethod
    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        """Generate a ``Prompt`` from a binary ground-truth mask."""
        ...


# ---------------------------------------------------------------------------
# Point strategies
# ---------------------------------------------------------------------------

class FGPointsPerSlice(PromptStrategy):
    n: ClassVar[int]
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.random_fg_points_per_slice(gt, self.n, seed)


class OnePointPerSlice(FGPointsPerSlice):
    name = "1_point_per_slice"
    n = 1

class FivePointsPerSlice(FGPointsPerSlice):
    name = "5_points_per_slice"
    n = 5

class TenPointsPerSlice(FGPointsPerSlice):
    name = "10_points_per_slice"
    n = 10


class CenterPointPerSlice(PromptStrategy):
    name = "center_point_per_slice"
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.center_of_largest_cc_per_slice(gt)


class PosNegFivePerSlice(PromptStrategy):
    name = "pos_neg_5_per_slice"
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.mixed_pos_neg_points_per_slice(gt, 5, seed)


class FGPoints3D(PromptStrategy):
    n: ClassVar[int]
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.random_fg_points_3d(gt, self.n, seed)


class OnePoint3D(FGPoints3D):
    name = "1_point_3d"
    n = 1

class FivePoints3D(FGPoints3D):
    name = "5_points_3d"
    n = 5

class TenPoints3D(FGPoints3D):
    name = "10_points_3d"
    n = 10


class Centroid3D(PromptStrategy):
    name = "centroid_3d"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.centroid_3d(gt)


# ---------------------------------------------------------------------------
# Box strategies
# ---------------------------------------------------------------------------

class Box3D(PromptStrategy):
    name = "box_3d"
    prompt_dim = 3
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.tight_box_3d(gt)


class Box3DJitter(PromptStrategy):
    name = "box_3d_jitter"
    prompt_dim = 3
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_3d(gt, seed)


class BoxPerSlice(PromptStrategy):
    name = "box_per_slice"
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.tight_box_per_slice(gt)


class BoxFrom3DPerSlice(PromptStrategy):
    name = "box_from_3d_per_slice"
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.box_from_3d_per_slice(gt)


class Box2DMiddleSlice(PromptStrategy):
    name = "box_2d_middle_slice"
    prompt_dim = 3
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.box_2d_middle_slice(gt)


# ---------------------------------------------------------------------------
# Interactive point strategies
# ---------------------------------------------------------------------------

class InteractivePointStrategy(PromptStrategy):
    """Base for interactive refinement strategies (point prompts only).

    Subclasses set ``_initial_cls`` (a static PromptStrategy class) and
    ``n_steps``.  The runner calls ``generate()`` for step 0 and
    ``generate_correction()`` for steps 1..n_steps.
    """

    required_prompt_types = {"points"}
    is_interactive = True
    n_steps: ClassVar[int] = 5
    _initial_cls: ClassVar[type[PromptStrategy]]

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        """Initial prompt (step 0)."""
        return self._initial_cls().generate(gt, seed)

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        """Corrective prompt: one random misclassified voxel."""
        return pt.sample_misclassified_point(pred, gt, seed)


class OnePoint3DInteractive5(InteractivePointStrategy):
    name = "1_point_3d_interactive_5steps"
    prompt_dim = 3
    _initial_cls = OnePoint3D
    n_steps = 5


class Centroid3DInteractive5(InteractivePointStrategy):
    name = "centroid_3d_interactive_5steps"
    prompt_dim = 3
    _initial_cls = Centroid3D
    n_steps = 5


class InteractivePerSlicePointStrategy(InteractivePointStrategy):
    """Interactive strategy that issues one corrective point per active slice.

    Active slices are those where either ``gt`` or ``pred`` contains foreground.
    """

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        """Corrective prompt: one random misclassified voxel per active slice."""
        return pt.sample_misclassified_point_per_slice(pred, gt, seed)


class OnePointPerSliceInteractive5(InteractivePerSlicePointStrategy):
    name = "1_point_per_slice_interactive_5steps"
    prompt_dim = 2
    _initial_cls = OnePointPerSlice
    n_steps = 5


class CenterPointPerSliceInteractive5(InteractivePerSlicePointStrategy):
    name = "center_point_per_slice_interactive_5steps"
    prompt_dim = 2
    _initial_cls = CenterPointPerSlice
    n_steps = 5




# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_ALL_STRATEGIES: list[type[PromptStrategy]] = [
    OnePointPerSlice,
    FivePointsPerSlice,
    TenPointsPerSlice,
    CenterPointPerSlice,
    PosNegFivePerSlice,
    OnePoint3D,
    FivePoints3D,
    TenPoints3D,
    Centroid3D,
    Box3D,
    Box3DJitter,
    BoxPerSlice,
    BoxFrom3DPerSlice,
    Box2DMiddleSlice,
    OnePoint3DInteractive5,
    Centroid3DInteractive5,
    OnePointPerSliceInteractive5,
    CenterPointPerSliceInteractive5,
]

STRATEGY_REGISTRY: dict[str, type[PromptStrategy]] = {s.name: s for s in _ALL_STRATEGIES}


def get_strategy(name: str) -> PromptStrategy:
    """Instantiate a prompt strategy by name."""
    if name not in STRATEGY_REGISTRY:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name]()
