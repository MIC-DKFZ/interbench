import numpy as np


class MaxFGSlicer:
    @staticmethod
    def get_slice(mask, axis, return_count=False):
        """Get the slice index for the maximal foreground value along the given axis."""
        if mask.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask.shape}")
        if axis not in (0, 1, 2):
            raise ValueError(f"Expected axis in (0, 1, 2), got {axis}")

        moved = np.moveaxis(mask, axis, 0)
        counts = moved.reshape(moved.shape[0], -1).sum(axis=1)
        if np.sum(counts) == 0:
            if return_count:
                return None, 0
            return None
        # If several slices tie for the max count, take the one nearest to the centroid of the tied
        # slices instead of np.argmax's first (lowest-index) one.
        ties = np.flatnonzero(counts == counts.max())
        slice_idx = int(ties[np.argmin(np.abs(ties - ties.mean()))])
        if return_count:
            return slice_idx, counts[slice_idx]
        return slice_idx

    @staticmethod
    def get_slice_axis(mask):
        """Get the slice which has the maximal foreground value along all 3 axes. The Axis and Slice should be returned."""
        if mask.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask.shape}")

        best_axis = 0
        best_slice = 0
        best_count = -1

        for axis in range(3):
            slice_idx = MaxFGSlicer.get_slice(mask, axis)
            if slice_idx is None:
                continue
            moved = np.moveaxis(mask, axis, 0)
            count = int(moved[slice_idx].sum())
            if count > best_count:
                best_count = count
                best_axis = axis
                best_slice = slice_idx

        if best_count <= 0:
            return None, None
        return best_axis, best_slice
