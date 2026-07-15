#!/usr/bin/env python3
"""Launch napari with a widget to generate interbench prompts from GT labels.

Usage:
    python scripts/napari_prompt_widget.py
"""

from typing import Any

import napari
import numpy as np
from magicgui import magicgui
from magicgui.widgets import CheckBox, ComboBox, Container, PushButton
from napari.layers import Labels

from interbench.strategies import get_strategy
from interbench.strategies.registry import STATIC_STRATEGIES
import interbench.strategies.boxes  # noqa: F401

# import interbench.strategies_v2.boxes_interpolation  # noqa: F401
import interbench.strategies.points  # noqa: F401

PROMPT_LAYER_NAMES = ("prompt_points_fg", "prompt_points_bg", "prompt_box_3d", "prompt_boxes_2d")
DEFAULT_STATIC_STRATEGY = "box__static__3d__bbox__volume"


def format_metadata(meta_org):
    meta_new = {}
    if "spacing" in meta_org:
        meta_new["scale"] = meta_org["spacing"]
    elif "affine" in meta_org:
        meta_new["affine"] = meta_org["affine"]
    if "origin" in meta_org:
        meta_new["translate"] = meta_org["origin"]
    if "direction" in meta_org:
        meta_new["rotate"] = meta_org["direction"]
    meta_new["metadata"] = meta_org
    return meta_new


def _iter_unified_boxes(prompt: Any) -> list[tuple[np.ndarray, int]]:
    """Return unified box prompts from the new schema, with legacy fallback."""
    boxes = getattr(prompt, "boxes", None)
    if boxes is not None:
        boxes = np.asarray(boxes, dtype=int)
        if boxes.ndim == 2 and boxes.shape == (3, 2):
            boxes = boxes[None, ...]
        if boxes.ndim != 3 or boxes.shape[1:] != (3, 2):
            raise ValueError(f"Expected boxes with shape (N, 3, 2), got {boxes.shape}")
        labels = getattr(prompt, "box_labels", None)
        if labels is None:
            labels = np.ones(len(boxes), dtype=int)
        else:
            labels = np.asarray(labels, dtype=int)
        if len(labels) != len(boxes):
            raise ValueError("box_labels length does not match boxes")
        return [(boxes[i], int(labels[i])) for i in range(len(boxes))]

    records: list[tuple[np.ndarray, int]] = []
    boxes_3d = getattr(prompt, "boxes_3d", None)
    if boxes_3d is not None:
        bb_min, bb_max = boxes_3d
        bb_min = np.asarray(bb_min, dtype=int)
        bb_max = np.asarray(bb_max, dtype=int)
        records.append(
            (
                np.array(
                    [[bb_min[0], bb_max[0]], [bb_min[1], bb_max[1]], [bb_min[2], bb_max[2]]],
                    dtype=int,
                ),
                int(getattr(prompt, "boxes_3d_label", 1) or 1),
            )
        )

    boxes_2d = getattr(prompt, "boxes_2d", None)
    if boxes_2d is not None:
        labels_2d = getattr(prompt, "boxes_2d_labels", None) or {}
        for s, box in sorted(boxes_2d.items()):
            jmin, kmin, jmax, kmax = np.asarray(box, dtype=int)
            records.append(
                (
                    np.array([[int(s), int(s)], [jmin, jmax], [kmin, kmax]], dtype=int),
                    int(labels_2d.get(int(s), 1)),
                )
            )
    return records


def _box_fixed_axis(box: np.ndarray) -> int | None:
    """Return the axis with zero extent for a 2D box, or ``None`` for a 3D box."""
    box = np.asarray(box, dtype=int)
    fixed_axes = np.flatnonzero(box[:, 0] == box[:, 1])
    if len(fixed_axes) != 1:
        return None
    return int(fixed_axes[0])


def _box_to_polygon(box: np.ndarray) -> np.ndarray:
    """Return a 3D polygon for a single-slice box in any axis."""
    box = np.asarray(box, dtype=float)
    axis = _box_fixed_axis(box)
    if axis is None:
        raise ValueError(f"Expected a 2D box with one fixed axis, got {box}")

    if axis == 0:
        i = float(box[0, 0])
        jmin, jmax = box[1]
        kmin, kmax = box[2]
        return np.array(
            [[i, jmin, kmin], [i, jmin, kmax], [i, jmax, kmax], [i, jmax, kmin]], dtype=float
        )
    if axis == 1:
        j = float(box[1, 0])
        imin, imax = box[0]
        kmin, kmax = box[2]
        return np.array(
            [[imin, j, kmin], [imin, j, kmax], [imax, j, kmax], [imax, j, kmin]], dtype=float
        )

    k = float(box[2, 0])
    imin, imax = box[0]
    jmin, jmax = box[1]
    return np.array(
        [[imin, jmin, k], [imin, jmax, k], [imax, jmax, k], [imax, jmin, k]], dtype=float
    )


def _boxes2d_polygons(boxes: list[tuple[np.ndarray, int]]) -> list[np.ndarray]:
    polys: list[np.ndarray] = []
    for box, _label in boxes:
        polys.append(_box_to_polygon(box))
    return polys


def _add_prompt_layers(
    viewer: napari.Viewer,
    prompt: Any,
    gt_shape: tuple[int, ...],
    gt_layer: Labels,
    prompt_dim: int,
) -> None:
    layer_xform = {
        "scale": gt_layer.scale,
        "translate": gt_layer.translate,
        "rotate": gt_layer.rotate,
        "shear": gt_layer.shear,
        "affine": gt_layer.affine,
        "units": gt_layer.units,
    }

    # Points
    if prompt.has_points:
        labels = (
            prompt.point_labels
            if prompt.point_labels is not None
            else np.ones(len(prompt.points), dtype=np.int8)
        )
        pts = prompt.points.astype(float)
        labels = labels.astype(int)
        fg = pts[labels == 1]
        bg = pts[labels == 0]
        if len(fg) > 0:
            layer_name = "prompt_points_fg"
            if layer_name in viewer.layers:
                lyr = viewer.layers[layer_name]
                lyr.data = np.vstack([np.asarray(lyr.data), fg])
            else:
                viewer.add_points(
                    fg,
                    name=layer_name,
                    size=8,
                    face_color="yellow",
                    **layer_xform,
                )
        if len(bg) > 0:
            layer_name = "prompt_points_bg"
            if layer_name in viewer.layers:
                lyr = viewer.layers[layer_name]
                lyr.data = np.vstack([np.asarray(lyr.data), bg])
            else:
                viewer.add_points(
                    bg,
                    name=layer_name,
                    size=8,
                    face_color="yellow",
                    **layer_xform,
                )

    boxes = _iter_unified_boxes(prompt)
    if not boxes:
        return

    polys = []
    volume_boxes = []
    for box, _label in boxes:
        if _box_fixed_axis(box) is None:
            volume_boxes.append(box)
        else:
            polys.append(_box_to_polygon(box))

    if polys:
        if "prompt_boxes_2d" in viewer.layers:
            lyr = viewer.layers["prompt_boxes_2d"]
            lyr.data = list(np.asarray(lyr.data, dtype=object)) + polys
        else:
            viewer.add_shapes(
                polys,
                shape_type="polygon",
                edge_color="yellow",
                face_color="transparent",
                edge_width=2,
                name="prompt_boxes_2d",
                **layer_xform,
            )

    if prompt_dim == 3 and volume_boxes:
        box_mask = np.zeros(gt_shape, dtype=np.uint8)
        for box in volume_boxes:
            lo = np.minimum(box[:, 0], box[:, 1]).astype(int)
            hi = np.maximum(box[:, 0], box[:, 1]).astype(int)
            lo = np.clip(lo, 0, np.array(gt_shape) - 1)
            hi = np.clip(hi, 0, np.array(gt_shape) - 1)
            box_mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = 1
        layer_name = "prompt_box_3d"
        if layer_name in viewer.layers:
            lyr = viewer.layers[layer_name]
            lyr.data = np.maximum(np.asarray(lyr.data, dtype=np.uint8), box_mask)
        else:
            viewer.add_image(
                box_mask.astype(float),
                name=layer_name,
                colormap="yellow",
                blending="additive",
                opacity=0.8,
                contrast_limits=(0.0, 1.0),
                **layer_xform,
            )


def _reset_prompt_layers(viewer: napari.Viewer) -> None:
    if "prompt_points_fg" in viewer.layers:
        viewer.layers["prompt_points_fg"].data = np.empty((0, 3), dtype=float)
    if "prompt_points_bg" in viewer.layers:
        viewer.layers["prompt_points_bg"].data = np.empty((0, 3), dtype=float)
    if "prompt_box_3d" in viewer.layers:
        lyr = viewer.layers["prompt_box_3d"]
        lyr.data = np.zeros_like(np.asarray(lyr.data), dtype=float)
    if "prompt_boxes_2d" in viewer.layers:
        viewer.layers["prompt_boxes_2d"].data = []


def main(label_layer: str | None = None) -> None:
    viewer = napari.Viewer(title="interbench prompt generator")
    strategy_names = sorted(STATIC_STRATEGIES.keys())
    default_strategy_name = (
        DEFAULT_STATIC_STRATEGY if DEFAULT_STATIC_STRATEGY in strategy_names else strategy_names[0]
    )

    @magicgui(
        call_button="Generate Prompt",
        gt_layer={"label": "GT labels layer"},
        label_value={"label": "GT label ID", "min": 0, "step": 1},
        strategy_name={"widget_type": ComboBox, "choices": strategy_names, "label": "Strategy"},
        use_seed={"label": "Use seed"},
        seed={"label": "Seed", "step": 1},
    )
    def prompt_widget(
        gt_layer: Labels,
        label_value: int = 1,
        strategy_name: str = default_strategy_name,
        use_seed: bool = True,
        seed: int = 42,
    ) -> None:
        if gt_layer is None:
            raise ValueError("Please select a GT labels layer.")

        gt_data = np.asarray(gt_layer.data)
        if gt_data.ndim != 3:
            raise ValueError(f"Expected a 3D labels layer, got shape {gt_data.shape}.")

        gt_binary = (gt_data == int(label_value)).astype(np.uint8)
        if gt_binary.sum() == 0:
            raise ValueError(f"Label {label_value} is empty in layer '{gt_layer.name}'.")

        strategy = get_strategy(strategy_name)
        seed_arg = int(seed) if use_seed else None
        prompt = strategy.generate(gt_binary, seed=seed_arg)

        if auto_reset_checkbox.value:
            _reset_prompt_layers(viewer)

        _add_prompt_layers(viewer, prompt, gt_data.shape, gt_layer, strategy.prompt_dim)

    auto_reset_checkbox = CheckBox(text="Auto reset", value=True)
    reset_prompt_button = PushButton(text="Reset Prompt Layers")
    reset_controls = Container(
        widgets=[auto_reset_checkbox, reset_prompt_button],
        layout="horizontal",
    )

    def _on_reset_button_clicked(event=None) -> None:
        _reset_prompt_layers(viewer)

    reset_prompt_button.changed.connect(_on_reset_button_clicked)
    try:
        reset_controls.native.layout().setContentsMargins(0, 0, 0, 0)
        prompt_widget.native.layout().setContentsMargins(0, 0, 0, 0)
        call_btn_native = prompt_widget.call_button.native
        call_btn_idx = prompt_widget.native.layout().indexOf(call_btn_native)
        if call_btn_idx >= 0:
            prompt_widget.native.layout().insertWidget(call_btn_idx, reset_controls.native)
        else:
            prompt_widget.append(reset_controls)
    except Exception:
        prompt_widget.append(reset_controls)

    from vidata.io import load_sitk

    data, meta = load_sitk(label_layer)
    data = data == 1
    formatted_meta = format_metadata(meta)
    viewer.add_labels(data, name="Segmentation", **formatted_meta)
    viewer.window.add_dock_widget(prompt_widget, area="right", name="Prompt Generator")
    try:
        prompt_widget.native.setMaximumWidth(280)
    except Exception:
        pass

    napari.run()


if __name__ == "__main__":
    label_layer = (
        "/path/to/demo_data/AbdominalOrganSegmentation_img0004_labels.nii.gz"
    )
    main(label_layer)
