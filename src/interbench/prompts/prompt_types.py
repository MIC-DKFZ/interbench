"""Canonical prompt representation for interactive segmentation.

All coordinates are in **image voxel space** (i, j, k) where axis 0 is the
through-plane (slice) dimension and axes 1, 2 are in-plane.  No RAS / SAR
conversions happen at this level — each model wrapper handles its own internal
coordinate transforms.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def merge_prompts(a: Prompt, b: Prompt) -> Prompt:
    """Merge an accumulated prompt with a newer corrective prompt.

    Points are concatenated.  2D boxes and their labels are merged by slice,
    with newer boxes replacing older boxes on the same slice.  Singleton fields
    such as a 3D box, its label, and mask prefer the newer prompt when present.
    """
    if not a.prompt_types and not b.prompt_types:
        return Prompt()
    points = None
    point_labels = None
    if a.has_points and b.has_points:
        points = np.concatenate([a.points, b.points], axis=0)
        point_labels = np.concatenate([a.point_labels, b.point_labels], axis=0)
    elif a.has_points:
        points = a.points
        point_labels = a.point_labels
    elif b.has_points:
        points = b.points
        point_labels = b.point_labels

    boxes = None
    box_labels = None
    if a.has_boxes and b.has_boxes:
        boxes = np.concatenate([a.boxes, b.boxes], axis=0)
        box_labels = np.concatenate([a.box_labels, b.box_labels], axis=0)
    elif a.has_boxes:
        boxes = a.boxes
        box_labels = a.box_labels
    elif b.has_boxes:
        boxes = b.boxes
        box_labels = b.box_labels

    return Prompt(
        points=points,
        point_labels=point_labels,
        boxes=boxes,
        box_labels=box_labels,
        mask=b.mask if b.has_mask else a.mask,
    )


@dataclass
class Prompt:
    """Container for one set of interactive prompts.

    At least one of the fields must be non-None.

    Attributes:
        points:       Nx3 array of voxel coordinates (i, j, k).
        point_labels: N array, 1 = foreground, 0 = background.
        boxes:        Nx3x2 array of box coordinates [[i_min, i_max], [j_min, j_max], [k_min, k_max]].
        box_labels:   N array, 1 = foreground, 0 = background.
        mask:         3D binary array, same shape as image.
    """

    points: np.ndarray | None = None
    point_labels: np.ndarray | None = None
    boxes: np.ndarray | None = None
    box_labels: np.ndarray | None = None
    mask: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Convenience queries
    # ------------------------------------------------------------------

    @property
    def has_points(self) -> bool:
        return self.points is not None and len(self.points) > 0

    @property
    def has_boxes(self) -> bool:
        return self.boxes is not None and len(self.boxes) > 0

    @property
    def has_mask(self) -> bool:
        return self.mask is not None

    def slices_with_prompts(self) -> np.ndarray:
        """Return sorted array of slice indices that have at least one prompt."""
        slices: set[int] = set()
        # TODO for all axis
        if self.has_points:
            slices.update(self.points[:, 0].astype(int).tolist())
        if self.has_boxes:
            slices.update(self.boxes[:, 0, 0].astype(int).tolist())
        return np.sort(list(slices))

    @property
    def prompt_types(self) -> set[str]:
        """Return the set of prompt type strings present."""
        types: set[str] = set()
        if self.has_points:
            types.add("points")
        if self.has_boxes:
            types.add("boxes")
        if self.has_mask:
            types.add("mask")
        return types

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_json(self) -> dict:
        d: dict = {}
        if self.has_points:
            d["points"] = self.points.tolist()
            d["point_labels"] = self.point_labels.tolist()
        if self.has_boxes:
            d["boxes"] = self.boxes.tolist()
            d["box_labels"] = self.box_labels.tolist()
        # mask is intentionally not serialised (too large)
        return d

    @classmethod
    def from_json(cls, data: dict) -> Prompt:
        points = np.array(data["points"]) if "points" in data else None
        point_labels = np.array(data["point_labels"]) if "point_labels" in data else None
        boxes = np.array(data["boxes"]) if "boxes" in data else None
        box_labels = np.array(data["box_labels"]) if "box_labels" in data else None

        return cls(
            points=points,
            point_labels=point_labels,
            boxes=boxes,
            box_labels=box_labels,
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> Prompt:
        with open(path) as f:
            return cls.from_json(json.load(f))
