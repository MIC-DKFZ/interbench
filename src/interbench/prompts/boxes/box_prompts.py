from interbench.prompts.boxes.box_utils import BBox
import numpy as np
from interbench.prompts.prompt_types import Prompt
from interbench.prompts.slice_utils import MaxFGSlicer


class Box3DPrompt:
    @staticmethod
    def _generate(mask: np.ndarray, *args, **kwargs) -> Prompt:
        boxes = BBox.box_3d(mask)
        if len(boxes) == 0:
            return Prompt()
        return Prompt(boxes=np.array(boxes, dtype=int), box_labels=np.array([1], dtype=int))


class Box2DSingleSlicePrompt:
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
        boxes = BBox.box_2d_single_slice(mask, slice=slice, axis=axis)
        if len(boxes) == 0:
            return Prompt()
        return Prompt(boxes=np.array(boxes, dtype=int), box_labels=np.array([1], dtype=int))


class Boxes2DSliceWisePrompt:
    @staticmethod
    def _generate(
        mask: np.ndarray,
        axis: int = 0,
    ) -> Prompt:
        boxes = BBox.box_2d_slice_wise(mask, axis=axis)
        if len(boxes) == 0:
            return Prompt()
        labels = np.ones(len(boxes), dtype=int)
        return Prompt(boxes=np.array(boxes, dtype=int), box_labels=np.array(labels, dtype=int))
