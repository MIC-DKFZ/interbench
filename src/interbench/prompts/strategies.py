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
    required_prompt_types: ClassVar[set[str]]  # e.g. {"points"}, {"boxes_2d"}

    @abstractmethod
    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        """Generate a ``Prompt`` from a binary ground-truth mask."""
        ...


# ---------------------------------------------------------------------------
# Point strategies
# ---------------------------------------------------------------------------

class FGPointsPerSlice(PromptStrategy):
    n: ClassVar[int]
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
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.center_of_largest_cc_per_slice(gt)


class PosNegFivePerSlice(PromptStrategy):
    name = "pos_neg_5_per_slice"
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.mixed_pos_neg_points_per_slice(gt, 5, seed)


class FGPoints3D(PromptStrategy):
    n: ClassVar[int]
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
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.centroid_3d(gt)


# ---------------------------------------------------------------------------
# Box strategies
# ---------------------------------------------------------------------------

class Box3D(PromptStrategy):
    name = "box_3d"
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.tight_box_3d(gt)


class Box3DJitter(PromptStrategy):
    name = "box_3d_jitter"
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_3d(gt, seed)


class BoxPerSlice(PromptStrategy):
    name = "box_per_slice"
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.tight_box_per_slice(gt)


class BoxFrom3DPerSlice(PromptStrategy):
    name = "box_from_3d_per_slice"
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.box_from_3d_per_slice(gt)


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
]

STRATEGY_REGISTRY: dict[str, type[PromptStrategy]] = {s.name: s for s in _ALL_STRATEGIES}


def get_strategy(name: str) -> PromptStrategy:
    """Instantiate a prompt strategy by name."""
    if name not in STRATEGY_REGISTRY:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name]()
