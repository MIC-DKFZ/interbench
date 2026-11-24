"""Strategy registry and lookup."""

from __future__ import annotations


from interbench.strategies.base import PromptStrategy, InteractivePromptStrategy

INTERACTIVE_STRATEGIES: dict[str, type[PromptStrategy]] = {}
STATIC_STRATEGIES: dict[str, type[PromptStrategy]] = {}
STRATEGY_REGISTRY: dict[str, type[PromptStrategy]] = {}


def register_static_strategy(cls: type[PromptStrategy]) -> type[PromptStrategy]:
    if issubclass(cls, InteractivePromptStrategy):
        raise TypeError(f"{cls.__name__} is interactive; use @register_interactive_strategy")
    STATIC_STRATEGIES[cls.name] = cls
    STRATEGY_REGISTRY[cls.name] = cls
    return cls


def register_interactive_strategy(
    cls: type[InteractivePromptStrategy],
) -> type[InteractivePromptStrategy]:
    if not issubclass(cls, InteractivePromptStrategy):
        raise TypeError(f"{cls.__name__} is not interactive; use @register_static_strategy")
    INTERACTIVE_STRATEGIES[cls.name] = cls
    STRATEGY_REGISTRY[cls.name] = cls
    return cls


def _register_static() -> None:
    """Import model modules to populate the registry.  Called once."""
    if STRATEGY_REGISTRY:
        return
    # Each module registers itself on import via ``register_model``.
    from interbench.strategies import (  # noqa: F401
        points,
        points_interactive,
        boxes,
        boxes_interactive,
        boxes_points_interactive,
        lasso,
        lasso_interactive,
        scribble,
        scribble_interactive,
        lasso_then_scribble_interactive,
        random_interactive,
        lasso_points_interactive,
    )


def get_strategy(name: str) -> PromptStrategy:
    """Instantiate a prompt strategy by name."""
    _register_static()
    if name not in STRATEGY_REGISTRY:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name]()


# from interbench.strategies.points import (
#     Points2DRandom,
#     Point3DRandom,
#     Points2DCentroid,
#     Points2DEdtCenter,
#     Point3DEdtCenter,
#     Point3DMaxFgEdtCenter,
#     Point3DCentroid,
# )
# from interbench.strategies.points_interactive import (
#     Point3DCentroidInteractive5steps,
#     Point3DRandomInteractive5steps,
#     Point3DEdtCenterInteractive5steps,
#     Points2DCentroidPerSliceInteractive5steps,
#     Points2DRandomPerSliceInteractive5steps,
#     Points2DEdtCenterPerSliceInteractive5steps,
#     Point3DCentroidPositiveInteractive5steps,
#     Point3DEdtCenterPositiveInteractive5steps,
#     Points2DCentroidPerSlicePositiveInteractive5steps,
#     Points2DEdtCenterPerSlicePositiveInteractive5steps,
# )
# from interbench.strategies.boxes import (
#     Box3D,
#     Boxes2DPerSlice,
#     Box2DRandomSlice,
#     Box2DMaxFgSlice,
#     Box2DMaxFgSliceAxisIndependent,
#     # Box2DMiddleSlice,
#     Box2DSingleSliceMiddleAxial,
#     Box2DSingleSliceMiddleCoronal,
#     Box2DSingleSliceMiddleSagittal,
#     Box2DEdtCenterSlice,
#     Box2DSlicewiseEdtSlice,
# )
# from interbench.strategies.boxes_interactive import (
#     Box3DInteractive5steps,
#     Box3DPositiveInteractive5steps,
#     Box2DRandomSliceInteractive5steps,
#     Box2DRandomSlicePositiveInteractive5steps,
#     # Box2DMiddleSliceInteractive5steps,
#     # Box2DMiddleSlicePositiveInteractive5steps,
#     Box2DMaxFgSliceInteractive5steps,
#     Box2DMaxFgSlicePositiveInteractive5steps,
#     Box2DEdtCenterSliceInteractive5steps,
#     Box2DEdtCenterSlicePositiveInteractive5steps,
#     Box2DSlicewiseEdtSliceInteractive5steps,
#     Box2DSlicewiseEdtSlicePositiveInteractive5steps,
#     Boxes2DPerSliceInteractive5steps,
#     # Boxes2DPerSliceRandomInteractive5steps,
#     Boxes2DPerSlicePositiveInteractive5steps,
#     Box2DMaxFgSliceAIInteractive5steps,
#     # Box2DMiddleSliceFGErrorInteractive5steps,
# )
# from interbench.strategies.box_points_interactions import (
#     Box3DPoint3DEdtCenterInteractive5steps,
#     Box3DPoint3DRandomInteractive5steps,
#     Box3DPoint3DRandomPositiveInteractive5steps,
#     Box3DPoint3DEdtCenterPositiveInteractive5steps,
#     Box2DMaxFgSlicePoint3DRandomInteractive5steps,
#     Box2DMaxFgSlicePoint3DEdtCenterInteractive5steps,
#     Box2DMaxFgSlicePoint3DRandomPositiveInteractive5steps,
#     Box2DMaxFgSlicePoint3DEdtCenterPositiveInteractive5steps,
#     Boxes2DPerSlicePoints2DRandomInteractive5steps,
#     Boxes2DPerSlicePoints2DEdtCenterInteractive5steps,
#     Boxes2DPerSlicePoints2DRandomPositiveInteractive5steps,
#     Boxes2DPerSlicePoints2DEdtCenterPositiveInteractive5steps,
# )

# ALL_STRATEGIES: list[type[PromptStrategy]] = [
#     Points2DRandom,
#     Point3DRandom,
#     Points2DCentroid,
#     Points2DEdtCenter,
#     Point3DEdtCenter,
#     Point3DMaxFgEdtCenter,
#     Point3DCentroid,
#     Point3DCentroidInteractive5steps,
#     Point3DRandomInteractive5steps,
#     Point3DEdtCenterInteractive5steps,
#     Points2DCentroidPerSliceInteractive5steps,
#     Points2DRandomPerSliceInteractive5steps,
#     Points2DEdtCenterPerSliceInteractive5steps,
#     Point3DCentroidPositiveInteractive5steps,
#     Point3DEdtCenterPositiveInteractive5steps,
#     Points2DCentroidPerSlicePositiveInteractive5steps,
#     Points2DEdtCenterPerSlicePositiveInteractive5steps,
#     Box3D,
#     Boxes2DPerSlice,
#     Box2DRandomSlice,
#     Box2DMaxFgSlice,
#     Box2DMaxFgSliceAxisIndependent,
#     Box2DSingleSliceMiddleAxial,
#     Box2DSingleSliceMiddleCoronal,
#     Box2DSingleSliceMiddleSagittal,
#     Box2DEdtCenterSlice,
#     Box2DSlicewiseEdtSlice,
#     Box3DInteractive5steps,
#     Box3DPositiveInteractive5steps,
#     Box2DRandomSliceInteractive5steps,
#     Box2DRandomSlicePositiveInteractive5steps,
#     # Box2DMiddleSliceInteractive5steps,
#     # Box2DMiddleSlicePositiveInteractive5steps,
#     Box2DMaxFgSliceInteractive5steps,
#     Box2DMaxFgSlicePositiveInteractive5steps,
#     Box2DEdtCenterSliceInteractive5steps,
#     Box2DEdtCenterSlicePositiveInteractive5steps,
#     Box2DSlicewiseEdtSliceInteractive5steps,
#     Box2DSlicewiseEdtSlicePositiveInteractive5steps,
#     Boxes2DPerSliceInteractive5steps,
#     Boxes2DPerSlicePositiveInteractive5steps,
#     Box3DPoint3DEdtCenterInteractive5steps,
#     Box3DPoint3DRandomInteractive5steps,
#     Box3DPoint3DRandomPositiveInteractive5steps,
#     Box3DPoint3DEdtCenterPositiveInteractive5steps,
#     Box2DMaxFgSlicePoint3DRandomInteractive5steps,
#     Box2DMaxFgSlicePoint3DEdtCenterInteractive5steps,
#     Box2DMaxFgSlicePoint3DRandomPositiveInteractive5steps,
#     Box2DMaxFgSlicePoint3DEdtCenterPositiveInteractive5steps,
#     Boxes2DPerSlicePoints2DRandomInteractive5steps,
#     Boxes2DPerSlicePoints2DEdtCenterInteractive5steps,
#     Boxes2DPerSlicePoints2DRandomPositiveInteractive5steps,
#     Boxes2DPerSlicePoints2DEdtCenterPositiveInteractive5steps,
#     Box2DMaxFgSliceAIInteractive5steps,
# ]


# from interbench.strategies.points_interactive import (
#     Point3DCentroidInteractive5steps,
#     Points2DCentroidPerSlicePositiveInteractive5steps,
#     Point3DEdtCenterInteractive5steps,
#     Points2DEdtCenterPerSliceInteractive5steps,
#     Point3DCentroidPositiveInteractive5steps,
#     Points2DCentroidPerSliceInteractive5steps,
#     Point3DEdtCenterPositiveInteractive5steps,
#     Points2DEdtCenterPerSlicePositiveInteractive5steps,
# )
#
# from interbench.strategies.base import PromptStrategy
# from interbench.strategies.boxes import (
#     Box3D,
#     Boxes2DPerSlice,
#     Boxes2DPerSliceFrom3D,
#     Box2DMiddleSlice,
#     Box2DMaxForegroundSlice,
#     Box2DMiddleSliceFrom3D,
# )
# from interbench.strategies.boxes_interpolation import (
#     Boxes2DPerSliceInterpolatedFrom3D,
#     Boxes2DPerSliceInterpolatedFrom3D2Parts,
#     Boxes2DPerSliceInterpolatedFrom3D4Parts,
#     Boxes2DPerSliceInterpolatedFrom3D8Parts,
#     Boxes2DPerSliceInterpolatedFrom3D16Parts,
#     Boxes2DPerSliceInterpolatedFrom3D32Parts,
# )
# from interbench.strategies.boxes_interactive import (
#     Box3DInteractive5steps,
#     Box3DPositiveInteractive5steps,
#     Boxes2DPerSliceInteractive5steps,
#     Boxes2DPerSlicePositiveInteractive5steps,
#     Boxes2DPerSliceFrom3DInteractive5steps,
#     Boxes2DPerSliceFrom3DPositiveInteractive5steps,
#     Box2DMiddleSliceInteractive5steps,
#     Box2DMiddleSlicePositiveInteractive5steps,
#     Box2DMiddleSliceFrom3DInteractive5steps,
#     Box2DMiddleSliceFrom3DPositiveInteractive5steps,
#     Box2DMaxFGSliceInteractive5steps,
# )
# from interbench.strategies.boxes_perturbed import (
#     Box3DPerturbedLow,
#     Box3DPerturbedMedium,
#     Box3DPerturbedHigh,
#     Boxes2DPerSlicePerturbedLow,
#     Boxes2DPerSlicePerturbedMedium,
#     Boxes2DPerSlicePerturbedHigh,
#     Boxes2DPerSliceFrom3DPerturbedLow,
#     Boxes2DPerSliceFrom3DPerturbedMedium,
#     Boxes2DPerSliceFrom3DPerturbedHigh,
#     Box2DMiddleSlicePerturbedLow,
#     Box2DMiddleSlicePerturbedMedium,
#     Box2DMiddleSlicePerturbedHigh,
#     Box2DMiddleSliceFrom3DPerturbedLow,
#     Box2DMiddleSliceFrom3DPerturbedMedium,
#     Box2DMiddleSliceFrom3DPerturbedHigh,
# )
# from interbench.strategies.points import (
#     Point3DCentroid,
#     Points2DCentroidPerSlice,
#     Points2DEdtCenterPerSlice,
#     Point3DEdtCenter,
# )
# from interbench.strategies.points_perturbed import (
#     Points2DEdtCenterPerSlicePerturbedLow,
#     Points2DEdtCenterPerSlicePerturbedMedium,
#     Points2DEdtCenterPerSlicePerturbedHigh,
#     Point3DEdtCenterPerturbedLow,
#     Point3DEdtCenterPerturbedMedium,
#     Point3DEdtCenterPerturbedHigh,
# )
# from interbench.strategies.box_points_interactions import (
#     Interactive2DBoxPointsPerSliceStrategy,
#     Interactive2DBoxPointsStrategy,
# )
#
# ALL_STRATEGIES: list[type[PromptStrategy]] = [
#     Box3D,
#     Boxes2DPerSlice,
#     Boxes2DPerSliceFrom3D,
#     Boxes2DPerSliceInterpolatedFrom3D,
#     Boxes2DPerSliceInterpolatedFrom3D2Parts,
#     Boxes2DPerSliceInterpolatedFrom3D4Parts,
#     Boxes2DPerSliceInterpolatedFrom3D8Parts,
#     Boxes2DPerSliceInterpolatedFrom3D16Parts,
#     Boxes2DPerSliceInterpolatedFrom3D32Parts,
#     Box2DMiddleSlice,
#     Box2DMaxForegroundSlice,
#     Box2DMaxFGSliceInteractive5steps,
#     Box2DMiddleSliceFrom3D,
#     Box3DInteractive5steps,
#     Boxes2DPerSliceInteractive5steps,
#     Boxes2DPerSliceFrom3DInteractive5steps,
#     Box2DMiddleSliceInteractive5steps,
#     Box2DMiddleSliceFrom3DInteractive5steps,
#     Box3DPositiveInteractive5steps,
#     Boxes2DPerSlicePositiveInteractive5steps,
#     Boxes2DPerSliceFrom3DPositiveInteractive5steps,
#     Box2DMiddleSlicePositiveInteractive5steps,
#     Box2DMiddleSliceFrom3DPositiveInteractive5steps,
#     Box3DPerturbedLow,
#     Box3DPerturbedMedium,
#     Box3DPerturbedHigh,
#     Boxes2DPerSlicePerturbedLow,
#     Boxes2DPerSlicePerturbedMedium,
#     Boxes2DPerSlicePerturbedHigh,
#     Boxes2DPerSliceFrom3DPerturbedLow,
#     Boxes2DPerSliceFrom3DPerturbedMedium,
#     Boxes2DPerSliceFrom3DPerturbedHigh,
#     Box2DMiddleSlicePerturbedLow,
#     Box2DMiddleSlicePerturbedMedium,
#     Box2DMiddleSlicePerturbedHigh,
#     Box2DMiddleSliceFrom3DPerturbedLow,
#     Box2DMiddleSliceFrom3DPerturbedMedium,
#     Box2DMiddleSliceFrom3DPerturbedHigh,
#     Point3DCentroid,
#     Points2DCentroidPerSlice,
#     Points2DEdtCenterPerSlice,
#     Points2DEdtCenterPerSlicePerturbedLow,
#     Points2DEdtCenterPerSlicePerturbedMedium,
#     Points2DEdtCenterPerSlicePerturbedHigh,
#     Point3DEdtCenter,
#     Point3DEdtCenterPerturbedLow,
#     Point3DEdtCenterPerturbedMedium,
#     Point3DEdtCenterPerturbedHigh,
#     Point3DCentroidInteractive5steps,
#     Points2DCentroidPerSlicePositiveInteractive5steps,
#     Point3DEdtCenterInteractive5steps,
#     Points2DEdtCenterPerSliceInteractive5steps,
#     Point3DCentroidPositiveInteractive5steps,
#     Points2DCentroidPerSliceInteractive5steps,
#     Point3DEdtCenterPositiveInteractive5steps,
#     Points2DEdtCenterPerSlicePositiveInteractive5steps,
#     Interactive2DBoxPointsPerSliceStrategy,
#     Interactive2DBoxPointsStrategy,
# ]
