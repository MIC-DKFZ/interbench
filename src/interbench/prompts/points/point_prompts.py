from interbench.prompts.points.point_utils import PointEDT
import numpy as np
from interbench.prompts.prompt_types import Prompt
from interbench.prompts.slice_utils import MaxFGSlicer


class Point3DPrompt:
    @staticmethod
    def _generate(mask: np.ndarray) -> Prompt:
        pnt = PointEDT.point_3d(mask)
        if pnt is None:
            return Prompt()
        return Prompt(points=pnt[np.newaxis], point_labels=np.array([1], dtype=np.int8))


class Point3DRandomPrompt:
    @staticmethod
    def _generate(mask: np.ndarray, seed: int | None = None) -> Prompt:
        """Select one foreground voxel using a local, reproducible RNG."""
        if mask.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask.shape}")

        foreground = np.argwhere(mask)
        if len(foreground) == 0:
            return Prompt()

        rng = np.random.default_rng(seed)
        point = foreground[rng.integers(len(foreground))]
        return Prompt(points=point[np.newaxis], point_labels=np.array([1], dtype=np.int8))


class Point2DSingleSlicePrompt:
    @staticmethod
    def _generate(
        mask: np.ndarray,
        axis: int | None = None,
        slice: int | None = None,
    ) -> Prompt:

        if axis is None:
            axis, slice = MaxFGSlicer.get_slice_axis(mask)
        elif slice is None:
            slice = MaxFGSlicer.get_slice(mask, axis)

        if slice is None:
            return Prompt()

        pnt = PointEDT.point_single_slice(mask, slice=slice, axis=axis)
        if pnt is None:
            return Prompt()
        return Prompt(points=pnt[np.newaxis], point_labels=np.array([1], dtype=np.int8))


class Point2DSliceWisePrompt:
    @staticmethod
    def _generate(mask: np.ndarray, axis: int = 0) -> Prompt:
        pnts = PointEDT.point_slice_wise(mask, axis=axis)
        if pnts is None or len(pnts) == 0:
            return Prompt()
        labels = np.ones(len(pnts), dtype=np.int8)
        return Prompt(points=pnts, point_labels=labels)
