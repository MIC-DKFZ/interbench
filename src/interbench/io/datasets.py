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


def get_modality(dataset_path: Path) -> str | None:
    """Modality of the dataset's first channel, from ``dataset.json`` (``channel_names``,
    or the older ``modality``), e.g. ``"CT"`` or ``"MRI"``; ``None`` when not declared."""
    with open(dataset_path / "dataset.json") as f:
        meta = json.load(f)
    channels = meta.get("channel_names") or meta.get("modality") or {}
    return channels.get("0")


def get_label_dict(dataset_path: Path, excluded_labels: list[int] | None = None) -> dict[str, int | list[int]]:
    """Read label names and IDs, preferring ``dataset_interbench.json``.

    In the interbench JSON, a label value can be a single ``int`` (semantic
    label) or a ``list[int]`` (grouped instance labels belonging to one class).
    Falls back to ``dataset.json`` when the interbench variant does not exist.
    """
    excluded = set(excluded_labels or [0])
    interbench_json = dataset_path / "dataset_interbench.json"
    ds_json = dataset_path / "dataset.json"
    meta_path = interbench_json if interbench_json.exists() else ds_json

    with open(meta_path) as f:
        meta = json.load(f)

    labels: dict[str, int | list[int]] = {}
    for name, value in meta.get("labels", {}).items():
        if isinstance(value, list):
            ids = [int(v) for v in value]
            if not all(v in excluded for v in ids):
                labels[name] = ids
        else:
            lid = int(value)
            if lid not in excluded:
                labels[name] = lid
    return labels


def expand_label_dict(
    label_dict: dict[str, int | list[int]],
    gt_data: np.ndarray,
) -> list[tuple[str, int]]:
    """Expand grouped instance labels into per-instance entries.

    For a label dict entry ``{"bone": [1, 2, 3]}``, this yields one
    ``(label_name, instance_id)`` tuple for each instance that is actually
    present in *gt_data*.  Single-int labels are passed through as-is
    (still filtered for presence).
    """
    present_ids = set(np.unique(gt_data).astype(int))
    result: list[tuple[str, int]] = []
    for label_name, label_id in label_dict.items():
        if isinstance(label_id, (list, tuple)):
            for iid in label_id:
                if iid in present_ids:
                    result.append((label_name, int(iid)))
        else:
            if int(label_id) in present_ids:
                result.append((label_name, int(label_id)))
    return result


def binarize_gt(gt_data: np.ndarray, label_id: int | list[int]) -> np.ndarray:
    """Create a binary mask for a single label or a group of instance labels."""
    if isinstance(label_id, (list, tuple)):
        return np.isin(gt_data, label_id).astype(np.uint8)
    return (gt_data == label_id).astype(np.uint8)
