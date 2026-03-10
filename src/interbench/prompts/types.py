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


@dataclass
class Prompt:
    """Container for one set of interactive prompts.

    At least one of the fields must be non-None.

    Attributes:
        points:       Nx3 array of voxel coordinates (i, j, k).
        point_labels: N array, 1 = foreground, 0 = background.
        boxes_3d:     Pair (min_ijk, max_ijk), each shape (3,).
        boxes_2d:     Dict mapping slice index → (imin, jmin, imax, jmax).
        mask:         3D binary array, same shape as image.
    """

    points: np.ndarray | None = None
    point_labels: np.ndarray | None = None
    boxes_3d: tuple[np.ndarray, np.ndarray] | None = None
    boxes_2d: dict[int, np.ndarray] | None = None
    mask: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Convenience queries
    # ------------------------------------------------------------------

    @property
    def has_points(self) -> bool:
        return self.points is not None and len(self.points) > 0

    @property
    def has_boxes_3d(self) -> bool:
        return self.boxes_3d is not None

    @property
    def has_boxes_2d(self) -> bool:
        return self.boxes_2d is not None and len(self.boxes_2d) > 0

    @property
    def has_mask(self) -> bool:
        return self.mask is not None

    def slices_with_prompts(self) -> np.ndarray:
        """Return sorted array of slice indices that have at least one prompt."""
        slices: set[int] = set()
        if self.has_points:
            slices.update(self.points[:, 0].astype(int).tolist())
        if self.has_boxes_2d:
            slices.update(self.boxes_2d.keys())
        return np.sort(list(slices))

    @property
    def prompt_types(self) -> set[str]:
        """Return the set of prompt type strings present."""
        types: set[str] = set()
        if self.has_points:
            types.add("points")
        if self.has_boxes_3d:
            types.add("boxes_3d")
        if self.has_boxes_2d:
            types.add("boxes_2d")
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
        if self.has_boxes_3d:
            d["boxes_3d"] = [self.boxes_3d[0].tolist(), self.boxes_3d[1].tolist()]
        if self.has_boxes_2d:
            d["boxes_2d"] = {str(k): v.tolist() for k, v in self.boxes_2d.items()}
        # mask is intentionally not serialised (too large)
        return d

    @classmethod
    def from_json(cls, data: dict) -> Prompt:
        points = np.array(data["points"]) if "points" in data else None
        point_labels = np.array(data["point_labels"]) if "point_labels" in data else None
        boxes_3d = None
        if "boxes_3d" in data:
            boxes_3d = (np.array(data["boxes_3d"][0]), np.array(data["boxes_3d"][1]))
        boxes_2d = None
        if "boxes_2d" in data:
            boxes_2d = {int(k): np.array(v) for k, v in data["boxes_2d"].items()}
        return cls(
            points=points,
            point_labels=point_labels,
            boxes_3d=boxes_3d,
            boxes_2d=boxes_2d,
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
