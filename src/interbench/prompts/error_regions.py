import numpy as np
from scipy import ndimage as ndi
from abc import ABC, abstractmethod
from typing import ClassVar


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Return a mask containing only the largest connected component."""
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    structure = np.ones((3,) * mask.ndim, dtype=bool)
    labels, n_labels = ndi.label(mask.astype(bool), structure=structure)
    if n_labels == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest_label = int(np.argmax(sizes))
    return labels == largest_label


def _nonzero_bbox(*masks: np.ndarray) -> tuple[slice, ...] | None:
    """Return the bounding box of the nonzero voxels of all *masks* (same shape), or None if there are none.

    Error regions only exist inside the bounding box of gt | pred, and labelling that box finds the same
    components in the same scan order as labelling the whole volume, so the helpers below work on it.
    Each axis is projected within the box found so far, so only the first projection reads every voxel.
    """
    box = [slice(None)] * masks[0].ndim
    for axis in range(masks[0].ndim):
        other = tuple(a for a in range(masks[0].ndim) if a != axis)
        proj = np.any(masks[0][tuple(box)], axis=other)
        for mask in masks[1:]:
            proj |= np.any(mask[tuple(box)], axis=other)
        idx = np.flatnonzero(proj)
        if idx.size == 0:
            return None
        box[axis] = slice(int(idx[0]), int(idx[-1]) + 1)
    return tuple(box)


# def _largest_error_component(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
#     """Return the largest connected FN or FP component.
#
#     FN and FP are labelled separately, then compared by voxel count.  This
#     prevents touching missed and hallucinated regions from being merged into
#     one correction box.
#     """
#     if gt.shape != pred.shape:
#         raise ValueError(f"Prediction shape {pred.shape} does not match GT shape {gt.shape}")
#
#     fn = _largest_component((gt == 1) & (pred == 0))
#     fp = _largest_component((gt == 0) & (pred == 1))
#     if int(fp.sum()) > int(fn.sum()):
#         return fp
#     return fn


def _largest_error_component_and_label(
    pred: np.ndarray, gt: np.ndarray
) -> tuple[np.ndarray, int | None]:
    """Return the largest connected FN or FP component and its prompt label."""
    if gt.shape != pred.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match GT shape {gt.shape}")

    component = np.zeros(gt.shape, dtype=bool)
    box = _nonzero_bbox(gt, pred)
    if box is None:
        return component, None
    gt, pred = gt[box], pred[box]

    fn = _largest_component((gt == 1) & (pred == 0))
    fp = _largest_component((gt == 0) & (pred == 1))

    fn_size = int(fn.sum())
    fp_size = int(fp.sum())

    if fn_size == 0 and fp_size == 0:
        return component, None

    if fp_size > fn_size:
        component[box] = fp
        return component, 0
    component[box] = fn
    return component, 1


def _largest_false_negative_component(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Return the largest connected false-negative component."""
    if gt.shape != pred.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match GT shape {gt.shape}")
    component = np.zeros(gt.shape, dtype=bool)
    box = _nonzero_bbox(gt)  # every FN voxel is a GT voxel
    if box is not None:
        component[box] = _largest_component((gt[box] == 1) & (pred[box] == 0))
    return component


def _moved_box(box: tuple[slice, ...], axis: int) -> tuple[slice, ...]:
    """*box* reordered like ``np.moveaxis(array, axis, 0)``."""
    return (box[axis],) + tuple(b for a, b in enumerate(box) if a != axis)


class ErrorRegionStrategy(ABC):
    @staticmethod
    def _validate_shapes(pred: np.ndarray, gt: np.ndarray) -> None:
        if pred.shape != gt.shape:
            raise ValueError(f"Prediction shape {pred.shape} does not match GT shape {gt.shape}")

    @staticmethod
    def _validate_3d(pred: np.ndarray, gt: np.ndarray) -> None:
        if gt.ndim != 3:
            raise ValueError(f"Expected 3D inputs, got shape {gt.shape}")
        if pred.ndim != 3:
            raise ValueError(f"Expected 3D inputs, got shape {pred.shape}")

    @staticmethod
    def _validate_axis(axis: int) -> None:
        if axis not in (0, 1, 2):
            raise ValueError(f"Expected axis in (0, 1, 2), got {axis}")

    @staticmethod
    @abstractmethod
    def largest_error_from_3d(pred: np.ndarray, gt: np.ndarray):
        pass

    @staticmethod
    @abstractmethod
    def largest_error_per_slice(pred: np.ndarray, gt: np.ndarray, axis):
        pass


class MixedErrorRegions(ErrorRegionStrategy):
    """Shared helpers for interactive error-region masks."""

    @staticmethod
    def all_errors_from_3d(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        """Every mis-predicted voxel, FN and FP alike.

        Unlike the ``largest_error_*`` helpers this keeps all components, so the
        prompt label cannot be decided here: it depends on which voxel is picked.
        """
        ErrorRegionStrategy._validate_3d(pred, gt)
        ErrorRegionStrategy._validate_shapes(pred, gt)
        return ((gt == 1) & (pred == 0)) | ((gt == 0) & (pred == 1))

    @staticmethod
    def largest_error_from_3d(pred: np.ndarray, gt: np.ndarray):
        ErrorRegionStrategy._validate_3d(pred, gt)
        ErrorRegionStrategy._validate_shapes(pred, gt)
        component, label = _largest_error_component_and_label(pred, gt)
        return component, label

    @staticmethod
    def largest_error_per_slice(pred: np.ndarray, gt: np.ndarray, axis):
        ErrorRegionStrategy._validate_3d(pred, gt)
        ErrorRegionStrategy._validate_shapes(pred, gt)
        ErrorRegionStrategy._validate_axis(axis)

        pred_slices = np.moveaxis(pred, axis, 0)
        gt_slices = np.moveaxis(gt, axis, 0)

        # Slices outside the bounding box of gt | pred have no errors; the others are cropped to it.
        components = np.zeros(gt_slices.shape, dtype=bool)
        labels = [None] * gt_slices.shape[0]
        box = _nonzero_bbox(gt, pred)
        if box is not None:
            box = _moved_box(box, axis)
            for s in range(box[0].start, box[0].stop):
                component, labels[s] = _largest_error_component_and_label(
                    pred_slices[s][box[1:]], gt_slices[s][box[1:]]
                )
                components[s][box[1:]] = component
        components = np.moveaxis(components, 0, axis)
        return components, labels


class FNErrorRegions(ErrorRegionStrategy):
    """Shared helpers for interactive error-region masks."""

    @staticmethod
    def all_errors_from_3d(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
        """Every missed voxel, across all components."""
        ErrorRegionStrategy._validate_3d(pred, gt)
        ErrorRegionStrategy._validate_shapes(pred, gt)
        return (gt == 1) & (pred == 0)

    @staticmethod
    def largest_error_from_3d(pred: np.ndarray, gt: np.ndarray):
        ErrorRegionStrategy._validate_3d(pred, gt)
        ErrorRegionStrategy._validate_shapes(pred, gt)
        component = _largest_false_negative_component(pred, gt)
        return component, 1

    @staticmethod
    def largest_error_per_slice(pred: np.ndarray, gt: np.ndarray, axis):
        ErrorRegionStrategy._validate_3d(pred, gt)
        ErrorRegionStrategy._validate_shapes(pred, gt)
        ErrorRegionStrategy._validate_axis(axis)

        pred_slices = np.moveaxis(pred, axis, 0)
        gt_slices = np.moveaxis(gt, axis, 0)

        # Slices outside the bounding box of the GT have no false negatives; the others are cropped to it.
        components = np.zeros(gt_slices.shape, dtype=bool)
        labels = [1] * gt_slices.shape[0]
        box = _nonzero_bbox(gt)
        if box is not None:
            box = _moved_box(box, axis)
            for s in range(box[0].start, box[0].stop):
                components[s][box[1:]] = _largest_false_negative_component(
                    pred_slices[s][box[1:]], gt_slices[s][box[1:]]
                )
        components = np.moveaxis(components, 0, axis)
        return components, labels
