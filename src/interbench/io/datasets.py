"""Dataset discovery and ground-truth extraction.

Expects the nnU-Net dataset layout::

    Dataset{ID:03d}_{Name}/
        dataset.json
        imagesTr/
            case_0000.nii.gz
        labelsTr/
            case.nii.gz
"""

from __future__ import annotations

import os
import json
from pathlib import Path

import numpy as np

from interbench.config import get_data_root

def get_dataset_path(identifier: int) -> Path:
    """Find the dataset directory for a given numeric ID."""
    root = get_data_root()
    prefix = f"Dataset{identifier:03d}"
    matches = sorted(root.glob(f"{prefix}*"))
    if not matches:
        raise FileNotFoundError(f"No dataset matching '{prefix}*' in {root}")
    return matches[0]


def get_image_gt_pairs(dataset_path: Path) -> list[tuple[Path, Path]]:
    """Return sorted list of (image_path, label_path) pairs."""
    images_dir = dataset_path / "imagesTr"
    labels_dir = dataset_path / "labelsTr"

    pairs = []
    if not images_dir.is_dir() or not labels_dir.is_dir():
        # Use dataset.json to find files if standard dirs are missing
        ds_json = dataset_path / "dataset.json"
        with open(ds_json) as f:
            meta = json.load(f)
        for case, paths in meta["dataset"].items():
            image_path = Path(os.path.expandvars(paths["images"][0]).replace("//", "/"))
            label_path = Path(os.path.expandvars(paths["label"]).replace("//", "/"))
            pairs.append((image_path, label_path))
    else:
        for label_file in sorted(labels_dir.glob("*.nii.gz")):
            case_id = label_file.name.replace(".nii.gz", "")
            image_file = images_dir / f"{case_id}_0000.nii.gz"
            if image_file.exists():
                pairs.append((image_file, label_file))
    return pairs


def get_label_dict(dataset_path: Path, excluded_labels: list[int] | None = None) -> dict[str, int]:
    """Read label names and IDs from dataset.json, excluding specified IDs."""
    excluded_labels = excluded_labels or [0]
    ds_json = dataset_path / "dataset.json"
    with open(ds_json) as f:
        meta = json.load(f)

    labels: dict[str, int] = {}
    for name, label_id in meta.get("labels", {}).items():
        lid = int(label_id)
        if lid not in excluded_labels:
            labels[name] = lid
    return labels


def binarize_gt(gt_data: np.ndarray, label_id: int) -> np.ndarray:
    """Create a binary mask for a single label."""
    return (gt_data == label_id).astype(np.uint8)
