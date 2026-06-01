"""Strategy registry and lookup."""

from __future__ import annotations

from interbench.strategies.points_interactive import (
    Point3DCentroidInteractive5steps,
    Points2DCentroidPerSlicePositiveInteractive5steps,
    Point3DEdtCenterInteractive5steps,
    Points2DEdtCenterPerSliceInteractive5steps,
    Point3DCentroidPositiveInteractive5steps,
    Points2DCentroidPerSliceInteractive5steps,
    Point3DEdtCenterPositiveInteractive5steps,
    Points2DEdtCenterPerSlicePositiveInteractive5steps,
)

from interbench.strategies.base import PromptStrategy
from interbench.strategies.boxes import (
    Box3D,
    Boxes2DPerSlice,
    Boxes2DPerSliceFrom3D,
    Box2DMiddleSlice,
    Box2DMiddleSliceFrom3D,
)
from interbench.strategies.boxes_interactive import (
    Box3DInteractive5steps,
    Box3DPositiveInteractive5steps,
    Boxes2DPerSliceInteractive5steps,
    Boxes2DPerSlicePositiveInteractive5steps,
    Boxes2DPerSliceFrom3DInteractive5steps,
    Boxes2DPerSliceFrom3DPositiveInteractive5steps,
    Box2DMiddleSliceInteractive5steps,
    Box2DMiddleSlicePositiveInteractive5steps,
    Box2DMiddleSliceFrom3DInteractive5steps,
    Box2DMiddleSliceFrom3DPositiveInteractive5steps,
)
from interbench.strategies.boxes_perturbed import (
    Box3DPerturbedLow,
    Box3DPerturbedMedium,
    Box3DPerturbedHigh,
    Boxes2DPerSlicePerturbedLow,
    Boxes2DPerSlicePerturbedMedium,
    Boxes2DPerSlicePerturbedHigh,
    Boxes2DPerSliceFrom3DPerturbedLow,
    Boxes2DPerSliceFrom3DPerturbedMedium,
    Boxes2DPerSliceFrom3DPerturbedHigh,
    Box2DMiddleSlicePerturbedLow,
    Box2DMiddleSlicePerturbedMedium,
    Box2DMiddleSlicePerturbedHigh,
    Box2DMiddleSliceFrom3DPerturbedLow,
    Box2DMiddleSliceFrom3DPerturbedMedium,
    Box2DMiddleSliceFrom3DPerturbedHigh,
)
from interbench.strategies.points import (
    Point3DCentroid,
    Points2DCentroidPerSlice,
    Points2DEdtCenterPerSlice,
    Point3DEdtCenter,
)
from interbench.strategies.points_perturbed import (
    Points2DEdtCenterPerSlicePerturbedLow,
    Points2DEdtCenterPerSlicePerturbedMedium,
    Points2DEdtCenterPerSlicePerturbedHigh,
    Point3DEdtCenterPerturbedLow,
    Point3DEdtCenterPerturbedMedium,
    Point3DEdtCenterPerturbedHigh,
)

ALL_STRATEGIES: list[type[PromptStrategy]] = [
    Box3D,
    Boxes2DPerSlice,
    Boxes2DPerSliceFrom3D,
    Box2DMiddleSlice,
    Box2DMiddleSliceFrom3D,
    Box3DInteractive5steps,
    Boxes2DPerSliceInteractive5steps,
    Boxes2DPerSliceFrom3DInteractive5steps,
    Box2DMiddleSliceInteractive5steps,
    Box2DMiddleSliceFrom3DInteractive5steps,
    Box3DPositiveInteractive5steps,
    Boxes2DPerSlicePositiveInteractive5steps,
    Boxes2DPerSliceFrom3DPositiveInteractive5steps,
    Box2DMiddleSlicePositiveInteractive5steps,
    Box2DMiddleSliceFrom3DPositiveInteractive5steps,
    Box3DPerturbedLow,
    Box3DPerturbedMedium,
    Box3DPerturbedHigh,
    Boxes2DPerSlicePerturbedLow,
    Boxes2DPerSlicePerturbedMedium,
    Boxes2DPerSlicePerturbedHigh,
    Boxes2DPerSliceFrom3DPerturbedLow,
    Boxes2DPerSliceFrom3DPerturbedMedium,
    Boxes2DPerSliceFrom3DPerturbedHigh,
    Box2DMiddleSlicePerturbedLow,
    Box2DMiddleSlicePerturbedMedium,
    Box2DMiddleSlicePerturbedHigh,
    Box2DMiddleSliceFrom3DPerturbedLow,
    Box2DMiddleSliceFrom3DPerturbedMedium,
    Box2DMiddleSliceFrom3DPerturbedHigh,
    Point3DCentroid,
    Points2DCentroidPerSlice,
    Points2DEdtCenterPerSlice,
    Points2DEdtCenterPerSlicePerturbedLow,
    Points2DEdtCenterPerSlicePerturbedMedium,
    Points2DEdtCenterPerSlicePerturbedHigh,
    Point3DEdtCenter,
    Point3DEdtCenterPerturbedLow,
    Point3DEdtCenterPerturbedMedium,
    Point3DEdtCenterPerturbedHigh,
    Point3DCentroidInteractive5steps,
    Points2DCentroidPerSlicePositiveInteractive5steps,
    Point3DEdtCenterInteractive5steps,
    Points2DEdtCenterPerSliceInteractive5steps,
    Point3DCentroidPositiveInteractive5steps,
    Points2DCentroidPerSliceInteractive5steps,
    Point3DEdtCenterPositiveInteractive5steps,
    Points2DEdtCenterPerSlicePositiveInteractive5steps,
]

STRATEGY_REGISTRY: dict[str, type[PromptStrategy]] = {s.name: s for s in ALL_STRATEGIES}


def get_strategy(name: str) -> PromptStrategy:
    """Instantiate a prompt strategy by name."""
    if name not in STRATEGY_REGISTRY:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name]()
