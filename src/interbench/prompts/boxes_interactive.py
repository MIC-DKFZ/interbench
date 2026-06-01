"""Interactive bounding-box prompt generation from prediction errors."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from interbench.prompts.boxes import _bbox_nd, _clamp_bbox
from interbench.prompts.prompt_types import Prompt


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


def _largest_error_component(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Return the largest connected FN or FP component.

    FN and FP are labelled separately, then compared by voxel count.  This
    prevents touching missed and hallucinated regions from being merged into
    one correction box.
    """
    if gt.shape != pred.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match GT shape {gt.shape}")

    fn = _largest_component((gt == 1) & (pred == 0))
    fp = _largest_component((gt == 0) & (pred == 1))
    if int(fp.sum()) > int(fn.sum()):
        return fp
    return fn


def _largest_error_component_and_label(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, int]:
    """Return the largest connected FN or FP component and its prompt label."""
    if gt.shape != pred.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match GT shape {gt.shape}")

    fn = _largest_component((gt == 1) & (pred == 0))
    fp = _largest_component((gt == 0) & (pred == 1))
    if int(fp.sum()) > int(fn.sum()):
        return fp, 0
    return fn, 1


def _largest_false_negative_component(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Return the largest connected false-negative component."""
    if gt.shape != pred.shape:
        raise ValueError(f"Prediction shape {pred.shape} does not match GT shape {gt.shape}")
    return _largest_component((gt == 1) & (pred == 0))


def largest_error_box_3d(pred: np.ndarray, gt: np.ndarray, seed: int | None = None) -> Prompt:
    """Return one tight 3D box around the largest connected FN or FP component.

    Returns an empty ``Prompt`` when no prediction errors remain.
    """
    del seed
    component, label = _largest_error_component_and_label(pred, gt)
    bb_min, bb_max = _bbox_nd(component)
    if bb_min is None:
        return Prompt()
    bb_min, bb_max = _clamp_bbox((bb_min, bb_max), gt)
    return Prompt(boxes_3d=(bb_min, bb_max), boxes_3d_label=label)


def largest_error_boxes_2d_per_slice(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Return tight 2D boxes around the largest FN or FP component per slice.

    Returns an empty ``Prompt`` when no prediction errors remain.
    """
    del seed
    if gt.ndim != 3 or pred.ndim != 3:
        raise ValueError(f"Expected 3D masks, got pred {pred.shape}, gt {gt.shape}")

    boxes_2d: dict[int, np.ndarray] = {}
    boxes_2d_labels: dict[int, int] = {}
    for s in range(gt.shape[0]):
        component, label = _largest_error_component_and_label(pred[s], gt[s])
        bb_min, bb_max = _bbox_nd(component)
        if bb_min is None:
            continue
        bb_min, bb_max = _clamp_bbox((bb_min, bb_max), gt[s])
        j_min, k_min = bb_min.astype(int)
        j_max, k_max = bb_max.astype(int)
        boxes_2d[int(s)] = np.array([j_min, k_min, j_max, k_max], dtype=int)
        boxes_2d_labels[int(s)] = label

    return Prompt(boxes_2d=boxes_2d, boxes_2d_labels=boxes_2d_labels) if boxes_2d else Prompt()


def largest_error_boxes_2d_per_slice_from_3d(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Project one 3D largest-error-component box into 2D boxes over its slice range."""
    del seed
    component, label = _largest_error_component_and_label(pred, gt)
    bb_min, bb_max = _bbox_nd(component)
    if bb_min is None:
        return Prompt()

    bb_min, bb_max = _clamp_bbox((bb_min, bb_max), gt)
    i_min, j_min, k_min = bb_min.astype(int)
    i_max, j_max, k_max = bb_max.astype(int)
    boxes_2d = {
        int(i): np.array([j_min, k_min, j_max, k_max], dtype=int)
        for i in range(i_min, i_max + 1)
    }
    boxes_2d_labels = {int(i): label for i in range(i_min, i_max + 1)}
    return Prompt(boxes_2d=boxes_2d, boxes_2d_labels=boxes_2d_labels)


def largest_error_box_2d_middle_slice(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Return a tight 2D box on the middle slice of the largest error component."""
    del seed
    component, label = _largest_error_component_and_label(pred, gt)
    bb_min, bb_max = _bbox_nd(component)
    if bb_min is None:
        return Prompt()

    i_min, _, _ = bb_min.astype(int)
    i_max, _, _ = bb_max.astype(int)
    target_mid = (i_min + i_max) / 2.0
    error_slices = np.where(component.any(axis=(1, 2)))[0]
    if len(error_slices) == 0:
        return Prompt()

    mid = int(error_slices[np.argmin(np.abs(error_slices - target_mid))])
    bb_min_2d, bb_max_2d = _bbox_nd(component[mid])
    if bb_min_2d is None:
        return Prompt()

    bb_min_2d, bb_max_2d = _clamp_bbox((bb_min_2d, bb_max_2d), gt[mid])
    j_min, k_min = bb_min_2d.astype(int)
    j_max, k_max = bb_max_2d.astype(int)
    return Prompt(
        boxes_2d={mid: np.array([j_min, k_min, j_max, k_max], dtype=int)},
        boxes_2d_labels={mid: label},
    )


def largest_error_box_2d_middle_slice_from_3d(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Return a middle-slice 2D box using the largest error component's 3D extent."""
    del seed
    component, label = _largest_error_component_and_label(pred, gt)
    bb_min, bb_max = _bbox_nd(component)
    if bb_min is None:
        return Prompt()

    bb_min, bb_max = _clamp_bbox((bb_min, bb_max), gt)
    i_min, j_min, k_min = bb_min.astype(int)
    i_max, j_max, k_max = bb_max.astype(int)
    target_mid = (i_min + i_max) / 2.0
    error_slices = np.where(component.any(axis=(1, 2)))[0]
    if len(error_slices) == 0:
        return Prompt()

    mid = int(error_slices[np.argmin(np.abs(error_slices - target_mid))])
    return Prompt(
        boxes_2d={mid: np.array([j_min, k_min, j_max, k_max], dtype=int)},
        boxes_2d_labels={mid: label},
    )


def false_negative_box_3d(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Return one tight 3D box around the largest false-negative component."""
    del seed
    component = _largest_false_negative_component(pred, gt)
    bb_min, bb_max = _bbox_nd(component)
    if bb_min is None:
        return Prompt()
    bb_min, bb_max = _clamp_bbox((bb_min, bb_max), gt)
    return Prompt(boxes_3d=(bb_min, bb_max), boxes_3d_label=1)


def false_negative_boxes_2d_per_slice(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Return tight 2D boxes around the largest false-negative component per slice."""
    del seed
    if gt.ndim != 3 or pred.ndim != 3:
        raise ValueError(f"Expected 3D masks, got pred {pred.shape}, gt {gt.shape}")

    boxes_2d: dict[int, np.ndarray] = {}
    boxes_2d_labels: dict[int, int] = {}
    for s in range(gt.shape[0]):
        component = _largest_false_negative_component(pred[s], gt[s])
        bb_min, bb_max = _bbox_nd(component)
        if bb_min is None:
            continue
        bb_min, bb_max = _clamp_bbox((bb_min, bb_max), gt[s])
        j_min, k_min = bb_min.astype(int)
        j_max, k_max = bb_max.astype(int)
        boxes_2d[int(s)] = np.array([j_min, k_min, j_max, k_max], dtype=int)
        boxes_2d_labels[int(s)] = 1

    return Prompt(boxes_2d=boxes_2d, boxes_2d_labels=boxes_2d_labels) if boxes_2d else Prompt()


def false_negative_boxes_2d_per_slice_from_3d(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Project one 3D largest-FN-component box into 2D boxes over its slice range."""
    del seed
    component = _largest_false_negative_component(pred, gt)
    bb_min, bb_max = _bbox_nd(component)
    if bb_min is None:
        return Prompt()

    bb_min, bb_max = _clamp_bbox((bb_min, bb_max), gt)
    i_min, j_min, k_min = bb_min.astype(int)
    i_max, j_max, k_max = bb_max.astype(int)
    boxes_2d = {
        int(i): np.array([j_min, k_min, j_max, k_max], dtype=int)
        for i in range(i_min, i_max + 1)
    }
    boxes_2d_labels = {int(i): 1 for i in range(i_min, i_max + 1)}
    return Prompt(boxes_2d=boxes_2d, boxes_2d_labels=boxes_2d_labels)


def false_negative_box_2d_middle_slice(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Return a tight 2D box on the middle slice of the largest FN component."""
    del seed
    component = _largest_false_negative_component(pred, gt)
    bb_min, bb_max = _bbox_nd(component)
    if bb_min is None:
        return Prompt()

    i_min, _, _ = bb_min.astype(int)
    i_max, _, _ = bb_max.astype(int)
    target_mid = (i_min + i_max) / 2.0
    fn_slices = np.where(component.any(axis=(1, 2)))[0]
    if len(fn_slices) == 0:
        return Prompt()

    mid = int(fn_slices[np.argmin(np.abs(fn_slices - target_mid))])
    bb_min_2d, bb_max_2d = _bbox_nd(component[mid])
    if bb_min_2d is None:
        return Prompt()

    bb_min_2d, bb_max_2d = _clamp_bbox((bb_min_2d, bb_max_2d), gt[mid])
    j_min, k_min = bb_min_2d.astype(int)
    j_max, k_max = bb_max_2d.astype(int)
    return Prompt(
        boxes_2d={mid: np.array([j_min, k_min, j_max, k_max], dtype=int)},
        boxes_2d_labels={mid: 1},
    )


def false_negative_box_2d_middle_slice_from_3d(
    pred: np.ndarray, gt: np.ndarray, seed: int | None = None
) -> Prompt:
    """Return a middle-slice 2D box using the largest FN component's 3D extent."""
    del seed
    component = _largest_false_negative_component(pred, gt)
    bb_min, bb_max = _bbox_nd(component)
    if bb_min is None:
        return Prompt()

    bb_min, bb_max = _clamp_bbox((bb_min, bb_max), gt)
    i_min, j_min, k_min = bb_min.astype(int)
    i_max, j_max, k_max = bb_max.astype(int)
    target_mid = (i_min + i_max) / 2.0
    fn_slices = np.where(component.any(axis=(1, 2)))[0]
    if len(fn_slices) == 0:
        return Prompt()

    mid = int(fn_slices[np.argmin(np.abs(fn_slices - target_mid))])
    return Prompt(
        boxes_2d={mid: np.array([j_min, k_min, j_max, k_max], dtype=int)},
        boxes_2d_labels={mid: 1},
    )
