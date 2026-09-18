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


class Box2DRandomAxialSlicePrompt:
    @staticmethod
    def _generate(mask: np.ndarray, seed: int | None = None) -> Prompt:
        """Create a tight box on one seeded-random foreground axial slice."""
        if mask.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask.shape}")

        foreground_slices = np.flatnonzero(np.any(mask, axis=(1, 2)))
        if len(foreground_slices) == 0:
            return Prompt()

        rng = np.random.default_rng(seed)
        slice_idx = int(foreground_slices[rng.integers(len(foreground_slices))])
        boxes = BBox.box_2d_single_slice(mask, slice=slice_idx, axis=0)
        return Prompt(boxes=np.asarray(boxes, dtype=int), box_labels=np.array([1], dtype=int))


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
