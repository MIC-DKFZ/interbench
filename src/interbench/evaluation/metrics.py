"""Evaluation metrics: Dice coefficient and Normalised Surface Distance."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def _check_mask_shapes(pred: np.ndarray, gt: np.ndarray) -> None:
    if pred.shape != gt.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match GT shape {gt.shape}")


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    """Sørensen–Dice coefficient.

    Returns NaN when both pred and gt are empty.
    """
    _check_mask_shapes(pred, gt)
    # count_nonzero treats any non-zero as foreground, so no full-volume bool
    # cast is needed for |pred| and |gt|; only the intersection needs a temp.
    n_pred = np.count_nonzero(pred)
    n_gt = np.count_nonzero(gt)
    total = n_pred + n_gt
    if total == 0:
        return float("nan")
    intersection = np.count_nonzero(np.logical_and(pred, gt))
    return float(2.0 * intersection / total)


def normalized_surface_distance(
    pred: np.ndarray,
    gt: np.ndarray,
    spacing: np.ndarray | None,
    tolerance: float = 2.0,
) -> float:
    """Normalised Surface Distance (NSD).

    Computes the fraction of surface voxels in both pred and gt whose closest
    counterpart on the other surface is within *tolerance*. With a *spacing*
    (per axis, e.g. in mm) distances are physical and *tolerance* is in the
    spacing's unit; with ``spacing=None`` they are Euclidean distances on the
    voxel grid and *tolerance* is in voxels (pixels), for data without a
    meaningful physical spacing.

    Returns NaN when both surfaces are empty.
    """
    _check_mask_shapes(pred, gt)
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)

    pred_surface = _get_surface(pred_bool)
    gt_surface = _get_surface(gt_bool)

    n_pred = pred_surface.sum()
    n_gt = gt_surface.sum()

    if n_pred == 0 and n_gt == 0:
        return float("nan")
    if n_pred == 0 or n_gt == 0:
        return 0.0

    # Distance from every voxel to the nearest surface voxel of the *other* mask
    dist_pred_to_gt = distance_transform_edt(~gt_surface, sampling=spacing)
    dist_gt_to_pred = distance_transform_edt(~pred_surface, sampling=spacing)

    pred_within_tol = (dist_pred_to_gt[pred_surface] <= tolerance).sum()
    gt_within_tol = (dist_gt_to_pred[gt_surface] <= tolerance).sum()

    return float((pred_within_tol + gt_within_tol) / (n_pred + n_gt))


def _get_surface(mask: np.ndarray) -> np.ndarray:
    """Extract the binary surface of a mask via erosion."""
    from scipy.ndimage import binary_erosion

    eroded = binary_erosion(mask, iterations=1)
    return mask & ~eroded
