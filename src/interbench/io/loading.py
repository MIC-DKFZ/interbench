"""NIfTI loading utilities.

Only `.nii.gz` / `.nii` are supported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import nibabel as nib
import numpy as np
from nibabel.orientations import io_orientation, ornt_transform


def load_nifti(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a NIfTI file in its native voxel orientation.

    Returns:
        data:    float32 array in native voxel order.
        affine:  4×4 affine matrix.
        spacing: 3-element array of voxel sizes (mm).
    """
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    affine = img.affine
    spacing = np.abs(np.diag(affine)[:3])
    return data, affine, spacing


def load_nifti_canonical(
    path: str | Path,
) -> tuple[np.ndarray, np.ndarray, Callable[[np.ndarray], nib.Nifti1Image], np.ndarray]:
    """Load NIfTI and reorient to *canonical* space (through-plane first).

    The image is first reoriented to RAS using nibabel, then transposed to
    (z, y, x) so that axis 0 is always the through-plane (slice) dimension.

    Returns:
        data:          float32 array ``(D, H, W)`` in canonical order.
        spacing:       3-element array ``(spacing_z, spacing_y, spacing_x)``.
        inv_transform: callable that maps a canonical-space 3-D array back
                       to a :class:`nib.Nifti1Image` in the *original*
                       orientation.
        affine:        the *original* NIfTI affine (useful for metadata).
    """
    img = nib.load(str(path))
    orig_affine = img.affine
    orig_orient = io_orientation(orig_affine)

    # Reorient to RAS
    ras_img = nib.as_closest_canonical(img)
    ras_orient = io_orientation(ras_img.affine)
    ras_affine = ras_img.affine

    # Transform that goes from RAS orientation back to original
    orient_back = ornt_transform(ras_orient, orig_orient)

    data_ras = ras_img.get_fdata(dtype=np.float32)  # (X_ras, Y_ras, Z_ras)
    data_can = data_ras.transpose(2, 1, 0)  # (Z, Y, X) — through-plane first

    spacing_ras = np.abs(np.diag(ras_affine)[:3])  # (sx, sy, sz)
    spacing_can = spacing_ras[::-1].copy()  # (sz, sy, sx)

    def inv_transform(arr: np.ndarray) -> nib.Nifti1Image:
        """Map a canonical (Z, Y, X) array back to the original orientation."""
        arr_ras = arr.transpose(2, 1, 0)  # back to (X, Y, Z)
        nii = nib.Nifti1Image(arr_ras, ras_affine)
        return nii.as_reoriented(orient_back)

    return data_can, spacing_can, inv_transform, orig_affine
