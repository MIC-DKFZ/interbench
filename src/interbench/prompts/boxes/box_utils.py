import numpy as np


def _bbox_nd(mask: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return tight bounding box around a 2D or 3D binary mask.

    Returns
    -------
    min_coords : np.ndarray or None
        Minimum coordinate of foreground pixels/voxels.
    max_coords : np.ndarray or None
        Maximum coordinate of foreground pixels/voxels.
    """
    if mask.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D mask, got shape {mask.shape}")

    coords = np.argwhere(mask)

    if coords.size == 0:
        return None, None

    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)

    return min_coords, max_coords


class BBox:
    @staticmethod
    def box_3d(mask: np.ndarray):
        bb_min, bb_max = _bbox_nd(mask)
        if bb_min is None:
            return []
        return [[[bb_min[0], bb_max[0]], [bb_min[1], bb_max[1]], [bb_min[2], bb_max[2]]]]

    @staticmethod
    def box_2d_single_slice(mask: np.ndarray, slice: int, axis: int):
        if mask.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
        if axis not in (0, 1, 2):
            raise ValueError(f"Expected axis in (0, 1, 2), got {axis}")

        slice_idx = int(slice)
        sl = np.moveaxis(mask, axis, 0)[slice_idx]
        bb_min, bb_max = _bbox_nd(sl)

        if bb_min is None:
            return []

        other_axes = [ax for ax in range(3) if ax != axis]
        min_coords = np.empty(3, dtype=int)
        max_coords = np.empty(3, dtype=int)
        min_coords[axis] = slice_idx
        max_coords[axis] = slice_idx

        for local_axis, original_axis in enumerate(other_axes):
            min_coords[original_axis] = int(bb_min[local_axis])
            max_coords[original_axis] = int(bb_max[local_axis])

        return [
            [
                [min_coords[0], max_coords[0]],
                [min_coords[1], max_coords[1]],
                [min_coords[2], max_coords[2]],
            ]
        ]

    @staticmethod
    def box_2d_slice_wise(mask: np.ndarray, axis: int):
        if mask.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
        if axis not in (0, 1, 2):
            raise ValueError(f"Expected axis in (0, 1, 2), got {axis}")

        boxes = []
        moved = np.moveaxis(mask, axis, 0)

        for slice_idx, sl in enumerate(moved):
            bb_min, bb_max = _bbox_nd(sl)
            if bb_min is None:
                continue

            other_axes = [ax for ax in range(3) if ax != axis]
            min_coords = np.empty(3, dtype=int)
            max_coords = np.empty(3, dtype=int)
            min_coords[axis] = slice_idx
            max_coords[axis] = slice_idx

            for local_axis, original_axis in enumerate(other_axes):
                min_coords[original_axis] = int(bb_min[local_axis])
                max_coords[original_axis] = int(bb_max[local_axis])

            boxes.append(
                [
                    [int(min_coords[0]), int(max_coords[0])],
                    [int(min_coords[1]), int(max_coords[1])],
                    [int(min_coords[2]), int(max_coords[2])],
                ]
            )

        return boxes
