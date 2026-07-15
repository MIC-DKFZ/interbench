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
