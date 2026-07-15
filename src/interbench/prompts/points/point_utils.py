import numpy as np
import edt


def _edt_peak(mask: np.ndarray) -> np.ndarray:
    fg = np.argwhere(mask)
    if len(fg) == 0:
        return None

    lo = np.maximum(fg.min(axis=0) - 1, 0)
    hi = np.minimum(fg.max(axis=0) + 1, np.array(mask.shape) - 1)
    crop = mask[tuple(slice(int(a), int(b) + 1) for a, b in zip(lo, hi))]

    dt = edt.edt(crop.astype(np.uint32))
    local_idx = np.asarray(np.unravel_index(int(np.argmax(dt)), dt.shape), dtype=int)
    return local_idx + lo.astype(int)


def _edt_peak_2d(mask: np.ndarray) -> np.ndarray:
    fg = np.argwhere(mask)
    if len(fg) == 0:
        return None

    lo = np.maximum(fg.min(axis=0) - 1, 0)
    hi = np.minimum(fg.max(axis=0) + 1, np.array(mask.shape) - 1)
    crop = mask[tuple(slice(int(a), int(b) + 1) for a, b in zip(lo, hi))]

    dt = edt.edt(crop.astype(np.uint32))
    local_idx = np.asarray(np.unravel_index(int(np.argmax(dt)), dt.shape), dtype=int)
    return local_idx + lo.astype(int)


class PointEDT:
    @staticmethod
    def point_3d(mask):
        """EDT Center in 3D as 3D Point"""
        if mask.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
        pnt = _edt_peak(mask)
        if pnt is None:
            return None
        return pnt.astype(int)

    @staticmethod
    def point_single_slice(mask, slice, axis):
        """EDT Center in 2D for the slice in the axis as a 3D Point"""
        if mask.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
        if axis not in (0, 1, 2):
            raise ValueError(f"Expected axis in (0, 1, 2), got {axis}")

        slice_idx = int(slice)
        sl = np.moveaxis(mask, axis, 0)[slice_idx]
        row_col = _edt_peak_2d(sl)
        if row_col is None:
            return None

        point = np.empty(3, dtype=int)
        point[axis] = slice_idx
        other_axes = [ax for ax in range(3) if ax != axis]
        point[other_axes[0]] = int(row_col[0])
        point[other_axes[1]] = int(row_col[1])
        return point

    @staticmethod
    def point_slice_wise(mask, axis):
        """EDT Center in 2D for each slice in the axis as a 3D Point"""
        if mask.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
        if axis not in (0, 1, 2):
            raise ValueError(f"Expected axis in (0, 1, 2), got {axis}")

        points = []
        moved = np.moveaxis(mask, axis, 0)
        other_axes = [ax for ax in range(3) if ax != axis]

        for slice_idx, sl in enumerate(moved):
            if not np.any(sl):
                continue

            row_col = _edt_peak_2d(sl)
            if row_col is None:
                continue
            point = np.empty(3, dtype=int)
            point[axis] = slice_idx
            point[other_axes[0]] = int(row_col[0])
            point[other_axes[1]] = int(row_col[1])
            points.append(point)

        if len(points) == 0:
            return None

        return np.asarray(points, dtype=int)
