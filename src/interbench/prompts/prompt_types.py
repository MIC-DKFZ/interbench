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
class ImagePrompt:
    """A single image-based (lasso / scribble) interaction.

    ``image`` is a small binary crop (values 0/1) of the interaction and ``bbox``
    localises it in canonical voxel space as half-open ``[[i0, i1], [j0, j1],
    [k0, k1]]`` intervals whose sizes match ``image.shape``.  Because lasso and
    scribble live on a single axis-aligned slice, exactly one of the three bbox
    dimensions has size 1 (the through-plane axis of the interaction).
    """

    kind: str  # "lasso" | "scribble"
    image: np.ndarray  # uint8 crop, one axis size 1, values 0/1
    bbox: list[list[int]]  # [[i0, i1], [j0, j1], [k0, k1]] half-open


def merge_prompts(a: Prompt, b: Prompt) -> Prompt:
    """Merge an accumulated prompt with a newer corrective prompt.

    Points are concatenated.  2D boxes and their labels are merged by slice,
    with newer boxes replacing older boxes on the same slice.  Image prompts
    (lasso / scribble) and their labels are concatenated.  Singleton fields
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

    image_prompts = None
    image_prompt_labels = None
    if a.has_image_prompts and b.has_image_prompts:
        image_prompts = a.image_prompts + b.image_prompts
        image_prompt_labels = np.concatenate([a.image_prompt_labels, b.image_prompt_labels], axis=0)
    elif a.has_image_prompts:
        image_prompts = a.image_prompts
        image_prompt_labels = a.image_prompt_labels
    elif b.has_image_prompts:
        image_prompts = b.image_prompts
        image_prompt_labels = b.image_prompt_labels

    return Prompt(
        points=points,
        point_labels=point_labels,
        boxes=boxes,
        box_labels=box_labels,
        mask=b.mask if b.has_mask else a.mask,
        image_prompts=image_prompts,
        image_prompt_labels=image_prompt_labels,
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
        image_prompts:       list of ImagePrompt (lasso / scribble interactions).
        image_prompt_labels: N array, 1 = foreground/include, 0 = background/exclude.
    """

    points: np.ndarray | None = None
    point_labels: np.ndarray | None = None
    boxes: np.ndarray | None = None
    box_labels: np.ndarray | None = None
    mask: np.ndarray | None = None
    image_prompts: list[ImagePrompt] | None = None
    image_prompt_labels: np.ndarray | None = None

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

    @property
    def has_image_prompts(self) -> bool:
        return self.image_prompts is not None and len(self.image_prompts) > 0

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
        if self.has_image_prompts:
            types.update(ip.kind for ip in self.image_prompts)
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
        # mask and image_prompts (lasso/scribble) are intentionally not serialised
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
