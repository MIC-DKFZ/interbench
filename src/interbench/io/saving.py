"""Saving predictions, prompts, and metadata."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from interbench.prompts.prompt_types import Prompt


def save_prediction(pred: np.ndarray, affine: np.ndarray, path: Path) -> None:
    """Save a binary segmentation mask as compressed NIfTI."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(pred.astype(np.uint8), affine)
    nib.save(img, str(path))


def save_prediction_nifti(img: nib.Nifti1Image, path: Path) -> None:
    """Save a pre-built NIfTI image (e.g. from inv_transform)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))


def save_prompt(prompt: Prompt, path: Path) -> None:
    prompt.save(path)


def save_case_meta(
    meta: dict,
    path: Path,
) -> None:
    """Save per-case metadata (gt_path, label_id, etc.) for later evaluation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)


def load_json(path: Path) -> dict:
    try:
        with open(path) as f:
            return json.load(f)

    except Exception as e:
        print(f"Failed to load JSON: {path}")
        print(f"Error: {e}")
        raise
