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
    

# Jittered Boxes

class Box3DJitter(PromptStrategy):
    name = "box_3d_jitter"
    prompt_dim = 3
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_3d(gt, seed)


class Box3DJitterMild(PromptStrategy):
    name = "box_3d_jitter_mild"
    prompt_dim = 3
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_3d(gt, seed, jitter_frac=0.025, scale_range=(0.9, 1.1))


class Box3DJitterHeavy(PromptStrategy):
    name = "box_3d_jitter_heavy"
    prompt_dim = 3
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_3d(gt, seed, jitter_frac=0.1, scale_range=(0.7, 1.3))


class Box3DJitterVeryHeavy(PromptStrategy):
    name = "box_3d_jitter_very_heavy"
    prompt_dim = 3
    required_prompt_types = {"boxes_3d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_3d(gt, seed, jitter_frac=0.2, scale_range=(0.5, 1.5))


class BoxFrom3DJitter(PromptStrategy):
    name = "box_from_3d_jitter"
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_from_3d_per_slice(gt, seed)


class BoxFrom3DJitterMild(PromptStrategy):
    name = "box_from_3d_jitter_mild"
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_from_3d_per_slice(
            gt, seed, jitter_frac=0.025, scale_range=(0.9, 1.1),
        )


class BoxFrom3DJitterHeavy(PromptStrategy):
    name = "box_from_3d_jitter_heavy"
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_from_3d_per_slice(
            gt, seed, jitter_frac=0.1, scale_range=(0.7, 1.3),
        )


class BoxFrom3DJitterVeryHeavy(PromptStrategy):
    name = "box_from_3d_jitter_very_heavy"
    prompt_dim = 2
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_from_3d_per_slice(
            gt, seed, jitter_frac=0.2, scale_range=(0.5, 1.5),
        )


class Box2DMiddleSliceJitter(PromptStrategy):
    name = "box_2d_middle_slice_jitter"
    prompt_dim = 3
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_2d_middle_slice(gt, seed)


class Box2DMiddleSliceJitterMild(PromptStrategy):
    name = "box_2d_middle_slice_jitter_mild"
    prompt_dim = 3
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_2d_middle_slice(gt, seed, jitter_frac=0.025, scale_range=(0.9, 1.1))


class Box2DMiddleSliceJitterHeavy(PromptStrategy):
    name = "box_2d_middle_slice_jitter_heavy"
    prompt_dim = 3
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_2d_middle_slice(gt, seed, jitter_frac=0.1, scale_range=(0.7, 1.3))


class Box2DMiddleSliceJitterVeryHeavy(PromptStrategy):
    name = "box_2d_middle_slice_jitter_very_heavy"
    prompt_dim = 3
    required_prompt_types = {"boxes_2d"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return bx.jittered_box_2d_middle_slice(gt, seed, jitter_frac=0.2, scale_range=(0.5, 1.5))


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

class Centroid3DInteractive2(InteractivePointStrategy):
    name = "centroid_3d_interactive_2steps"
    prompt_dim = 3
    _initial_cls = Centroid3D
    n_steps = 2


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

class CenterPointPerSliceInteractive2(InteractivePerSlicePointStrategy):
    name = "center_point_per_slice_interactive_2steps"
    prompt_dim = 2
    _initial_cls = CenterPointPerSlice
    n_steps = 2


# ---------------------------------------------------------------------------
# Positive-only interactive strategies (no negative corrective points)
# ---------------------------------------------------------------------------

class PositiveOnlyInteractiveStrategy(InteractivePointStrategy):
    """Interactive strategy that only adds positive (false-negative) corrective points.

    When no false negatives remain, ``generate_correction`` returns an empty
    Prompt — the runner pads remaining iterations with the current prediction.
    """

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return pt.sample_false_negative_point(pred, gt, seed)


class PositiveOnlyPerSliceInteractiveStrategy(InteractivePerSlicePointStrategy):
    """Per-slice variant: one positive-only corrective point per active slice."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return pt.sample_false_negative_point_per_slice(pred, gt, seed)


class Centroid3DPosOnly5(PositiveOnlyInteractiveStrategy):
    name = "centroid_3d_pos_only_5steps"
    prompt_dim = 3
    _initial_cls = Centroid3D
    n_steps = 5


class Centroid3DPosOnly2(PositiveOnlyInteractiveStrategy):
    name = "centroid_3d_pos_only_2steps"
    prompt_dim = 3
    _initial_cls = Centroid3D
    n_steps = 2


class CenterPointPerSlicePosOnly5(PositiveOnlyPerSliceInteractiveStrategy):
    name = "center_point_per_slice_pos_only_5steps"
    prompt_dim = 2
    _initial_cls = CenterPointPerSlice
    n_steps = 5


class CenterPointPerSlicePosOnly2(PositiveOnlyPerSliceInteractiveStrategy):
    name = "center_point_per_slice_pos_only_2steps"
    prompt_dim = 2
    _initial_cls = CenterPointPerSlice
    n_steps = 2


# ---------------------------------------------------------------------------
# EDT-based center point strategies
# ---------------------------------------------------------------------------

class EDTCenter3D(PromptStrategy):
    name = "edt_center_3d"
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.edt_center_point_3d(gt, seed, noise_sigma=0.0)


class EDTCenter3DNoise(PromptStrategy):
    """EDT center point with Gaussian-weighted sampling noise."""
    noise_sigma: float = 0.5
    prompt_dim = 3
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.edt_center_point_3d(gt, seed, noise_sigma=self.noise_sigma)


class EDTCenter3DNoise05(EDTCenter3DNoise):
    name = "edt_center_3d_noise_05"
    noise_sigma = 0.5


class EDTCenter3DNoise10(EDTCenter3DNoise):
    name = "edt_center_3d_noise_10"
    noise_sigma = 1.0


class EDTCenter3DNoise20(EDTCenter3DNoise):
    name = "edt_center_3d_noise_20"
    noise_sigma = 2.0


class EDTCenterPerSlice(PromptStrategy):
    name = "edt_center_per_slice"
    noise_sigma: float = 0.0
    prompt_dim = 2
    required_prompt_types = {"points"}

    def generate(self, gt: np.ndarray, seed: int | None = None) -> Prompt:
        return pt.edt_center_point_per_slice(gt, seed, noise_sigma=self.noise_sigma)


class EDTCenterPerSliceNoise05(EDTCenterPerSlice):
    name = "edt_center_per_slice_noise_05"
    noise_sigma = 0.5


class EDTCenterPerSliceNoise10(EDTCenterPerSlice):
    name = "edt_center_per_slice_noise_10"
    noise_sigma = 1.0


class EDTCenterPerSliceNoise20(EDTCenterPerSlice):
    name = "edt_center_per_slice_noise_20"
    noise_sigma = 2.0


# ---------------------------------------------------------------------------
# CC-based interactive correction strategies (target largest error region)
# ---------------------------------------------------------------------------

class CCBasedInteractiveStrategy(InteractivePointStrategy):
    """Interactive strategy using largest-error-CC correction."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return pt.sample_largest_error_cc_point(pred, gt, seed)


class CCBasedPerSliceInteractiveStrategy(InteractivePerSlicePointStrategy):
    """Per-slice variant: largest-error-CC correction per active slice."""

    def generate_correction(
        self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None
    ) -> Prompt:
        return pt.sample_largest_error_cc_point_per_slice(pred, gt, seed)


class Centroid3DCCInteractive5(CCBasedInteractiveStrategy):
    name = "centroid_3d_cc_interactive_5steps"
    prompt_dim = 3
    _initial_cls = Centroid3D
    n_steps = 5


class CenterPointPerSliceCCInteractive5(CCBasedPerSliceInteractiveStrategy):
    name = "center_point_per_slice_cc_interactive_5steps"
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
    Box3DJitterMild,
    Box3DJitterHeavy,
    Box3DJitterVeryHeavy,
    BoxFrom3DJitter,
    BoxFrom3DJitterMild,
    BoxFrom3DJitterHeavy,
    BoxFrom3DJitterVeryHeavy,
    BoxPerSlice,
    BoxFrom3DPerSlice,
    Box2DMiddleSlice,
    Box2DMiddleSliceJitter,
    Box2DMiddleSliceJitterMild,
    Box2DMiddleSliceJitterHeavy,
    Box2DMiddleSliceJitterVeryHeavy,
    EDTCenter3D,
    EDTCenter3DNoise05,
    EDTCenter3DNoise10,
    EDTCenter3DNoise20,
    EDTCenterPerSlice,
    EDTCenterPerSliceNoise05,
    EDTCenterPerSliceNoise10,
    EDTCenterPerSliceNoise20,
    OnePoint3DInteractive5,
    Centroid3DInteractive5,
    Centroid3DInteractive2,
    OnePointPerSliceInteractive5,
    CenterPointPerSliceInteractive5,
    CenterPointPerSliceInteractive2,
    Centroid3DPosOnly5,
    Centroid3DPosOnly2,
    CenterPointPerSlicePosOnly5,
    CenterPointPerSlicePosOnly2,
    Centroid3DCCInteractive5,
    CenterPointPerSliceCCInteractive5,
]

STRATEGY_REGISTRY: dict[str, type[PromptStrategy]] = {s.name: s for s in _ALL_STRATEGIES}


def get_strategy(name: str) -> PromptStrategy:
    """Instantiate a prompt strategy by name."""
    if name not in STRATEGY_REGISTRY:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name]()
