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
    prefix = f"Dataset{identifier:03d}_"
    matches = sorted(p for p in root.glob(f"{prefix}*") if p.is_dir())
    if not matches:
        raise FileNotFoundError(f"No dataset folder '{prefix}*' in {root}")
    if len(matches) > 1:
        raise ValueError(f"Several dataset folders for ID {identifier} in {root}: {[m.name for m in matches]}")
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

    ``dataset_interbench.json``, if present, replaces the ``labels`` of ``dataset.json``. There a label value can be a
    single ``int`` (one target) or a ``list[int]`` (instance labels of one class, each present instance is a target).
    Excluded labels are dropped, also from groups, a label ID listed twice is used once, and a group left empty is
    dropped. In ``dataset.json`` a list value is an nnU-Net region, which interbench does not support.
    """
    excluded = set(excluded_labels or [0])
    interbench_json = dataset_path / "dataset_interbench.json"
    ds_json = dataset_path / "dataset.json"
    meta_path = interbench_json if interbench_json.exists() else ds_json

    with open(meta_path) as f:
        meta = json.load(f)

    labels: dict[str, int | list[int]] = {}
    seen: set[int] = set()
    for name, value in meta.get("labels", {}).items():
        if isinstance(value, list):
            if meta_path == ds_json:
                raise ValueError(
                    f"{ds_json}: label '{name}' is a list of label values (an nnU-Net region). Write a "
                    "dataset_interbench.json whose 'labels' give each target as one label value, or as a list of the "
                    "instance labels of one class."
                )
            ids = []
            for v in value:
                v = int(v)
                if v not in excluded and v not in seen:
                    seen.add(v)
                    ids.append(v)
            if ids:
                labels[name] = ids
        else:
            lid = int(value)
            if lid not in excluded and lid not in seen:
                seen.add(lid)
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
