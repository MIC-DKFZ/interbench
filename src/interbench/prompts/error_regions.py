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

    fn = _largest_component((gt == 1) & (pred == 0))
    fp = _largest_component((gt == 0) & (pred == 1))

    fn_size = int(fn.sum())
    fp_size = int(fp.sum())

    if fn_size == 0 and fp_size == 0:
        return np.zeros_like(gt, dtype=bool), None

    if fp_size > fn_size:
        return fp, 0
    return fn, 1


def _largest_false_negative_component(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Return the largest connected false-negative component."""
    if gt.shape != pred.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match GT shape {gt.shape}")
    return _largest_component((gt == 1) & (pred == 0))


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

        components = []
        labels = []
        for s in range(gt_slices.shape[0]):
            component, label = _largest_error_component_and_label(pred_slices[s], gt_slices[s])
            components.append(component)
            labels.append(label)
        components = np.array(components)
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

        components = []
        labels = []
        for s in range(gt_slices.shape[0]):
            component = _largest_false_negative_component(pred_slices[s], gt_slices[s])
            components.append(component)
            labels.append(1)
        components = np.array(components)
        components = np.moveaxis(components, 0, axis)
        return components, labels
