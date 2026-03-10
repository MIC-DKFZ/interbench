"""Saving predictions, prompts, and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from interbench.prompts.types import Prompt


def save_prediction(pred: np.ndarray, affine: np.ndarray, path: Path) -> None:
    """Save a binary segmentation mask as compressed NIfTI."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(pred.astype(np.uint8), affine)
    nib.save(img, str(path))


def save_prompt(prompt: Prompt, path: Path) -> None:
    prompt.save(path)


def save_metrics(metrics: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def load_metrics(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)
