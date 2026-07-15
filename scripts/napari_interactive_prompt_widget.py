#!/usr/bin/env python3
"""Launch napari with a widget for interactive prompt simulation.

Usage:
    python scripts/napari_interactive_prompt_widget.py
"""

from typing import Any

import napari
import numpy as np
from magicgui import magicgui
from magicgui.widgets import CheckBox, ComboBox, Container, PushButton
from napari.layers import Labels
from scipy import ndimage as ndi

from interbench.strategies import get_strategy
from interbench.strategies.registry import INTERACTIVE_STRATEGIES

# import interbench.strategies.boxes  # noqa: F401
#
# # import interbench.strategies.boxes_interactive  # noqa: F401
# import interbench.strategies.boxes_interpolation  # noqa: F401
# import interbench.strategies.box_points_interactions  # noqa: F401
# import interbench.strategies.points  # noqa: F401
# import interbench.strategies.points_interactive  # noqa: F401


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


def _legacy_2d_box_to_unified(s: int, box: np.ndarray) -> np.ndarray:
    """Convert legacy ``(j_min, k_min, j_max, k_max)`` boxes to the unified format."""
    j_min, k_min, j_max, k_max = np.asarray(box, dtype=int)
    return np.array([[s, s], [j_min, j_max], [k_min, k_max]], dtype=int)


def _legacy_3d_box_to_unified(boxes_3d) -> np.ndarray:
    """Convert legacy 3D box tuples to the unified format."""
    bb_min, bb_max = boxes_3d
    bb_min = np.asarray(bb_min, dtype=int)
    bb_max = np.asarray(bb_max, dtype=int)
    return np.array(
        [[bb_min[0], bb_max[0]], [bb_min[1], bb_max[1]], [bb_min[2], bb_max[2]]],
        dtype=int,
    )


def _iter_unified_boxes(prompt: Any) -> list[tuple[np.ndarray, int]]:
    """Return unified boxes and labels from either the new or legacy prompt schema."""
    if getattr(prompt, "boxes", None) is not None:
        boxes = np.asarray(prompt.boxes, dtype=int)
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
        records.append(
            (
                _legacy_3d_box_to_unified(boxes_3d),
                int(getattr(prompt, "boxes_3d_label", 1) or 1),
            )
        )

    boxes_2d = getattr(prompt, "boxes_2d", None)
    if boxes_2d is not None:
        labels_2d = getattr(prompt, "boxes_2d_labels", None) or {}
        for s, box in sorted(boxes_2d.items()):
            records.append(
                (
                    _legacy_2d_box_to_unified(int(s), box),
                    int(labels_2d.get(int(s), 1)),
                )
            )
    return records


def _set_prompt_points_layer(
    viewer: napari.Viewer, layer_name: str, prompt: Any, gt_layer: Labels
) -> None:
    layer_xform = {
        "scale": gt_layer.scale,
        "translate": gt_layer.translate,
        "rotate": gt_layer.rotate,
        "shear": gt_layer.shear,
        "affine": gt_layer.affine,
        "units": gt_layer.units,
    }
    if not prompt.has_points:
        pts = np.empty((0, 3), dtype=float)
        colors: str | np.ndarray = "yellow"
    else:
        labels = (
            prompt.point_labels
            if prompt.point_labels is not None
            else np.ones(len(prompt.points), dtype=np.int8)
        ).astype(int)
        pts = prompt.points.astype(float)
        colors = np.zeros((len(pts), 4), dtype=float)
        if layer_name == "prompt_initial_interaction":
            colors[labels == 1] = np.array([1.0, 1.0, 0.0, 1.0])  # yellow
            colors[labels == 0] = np.array([1.0, 1.0, 0.0, 1.0])  # yellow
        else:
            colors[labels == 1] = np.array([0.0, 1.0, 0.0, 1.0])  # green (positive)
            colors[labels == 0] = np.array([1.0, 0.0, 0.0, 1.0])  # red (negative)

    if layer_name in viewer.layers:
        lyr = viewer.layers[layer_name]
        lyr.data = pts
        if len(pts) > 0:
            lyr.face_color = colors
        return
    viewer.add_points(
        pts,
        name=layer_name,
        size=8,
        face_color=colors,
        **layer_xform,
    )


def _reset_prompt_layers(viewer: napari.Viewer) -> None:
    if "prompt_points_fg" in viewer.layers:
        viewer.layers["prompt_points_fg"].data = np.empty((0, 3), dtype=float)
    if "prompt_points_bg" in viewer.layers:
        viewer.layers["prompt_points_bg"].data = np.empty((0, 3), dtype=float)
    if "prompt_initial_interaction" in viewer.layers:
        viewer.layers["prompt_initial_interaction"].data = np.empty((0, 3), dtype=float)
    if "prompt_correction_interaction" in viewer.layers:
        viewer.layers["prompt_correction_interaction"].data = np.empty((0, 3), dtype=float)
    if "prompt_initial_box_3d" in viewer.layers:
        viewer.layers["prompt_initial_box_3d"].data = np.zeros_like(
            viewer.layers["prompt_initial_box_3d"].data, dtype=np.uint8
        )
    if "prompt_correction_box_3d" in viewer.layers:
        viewer.layers["prompt_correction_box_3d"].data = np.zeros_like(
            viewer.layers["prompt_correction_box_3d"].data, dtype=np.uint8
        )
    if "prompt_initial_boxes_2d" in viewer.layers:
        viewer.layers["prompt_initial_boxes_2d"].data = []
    if "prompt_correction_boxes_2d" in viewer.layers:
        viewer.layers["prompt_correction_boxes_2d"].data = []


def _box_to_polygon(box: np.ndarray) -> np.ndarray:
    box = np.asarray(box, dtype=float)
    s = float((box[0, 0] + box[0, 1]) / 2.0)
    jmin, jmax = box[1]
    kmin, kmax = box[2]
    return np.array(
        [[s, jmin, kmin], [s, jmin, kmax], [s, jmax, kmax], [s, jmax, kmin]], dtype=float
    )


def _boxes_to_polygons(boxes: list[tuple[np.ndarray, int]]) -> list[np.ndarray]:
    return [_box_to_polygon(box) for box, _label in boxes]


def _boxes_to_mask(boxes: list[tuple[np.ndarray, int]], gt_shape: tuple[int, ...]) -> np.ndarray:
    mask = np.zeros(gt_shape, dtype=np.uint8)
    for box, _label in boxes:
        box = np.asarray(box, dtype=int)
        lo = np.minimum(box[:, 0], box[:, 1])
        hi = np.maximum(box[:, 0], box[:, 1])
        lo = np.clip(lo, 0, np.array(gt_shape) - 1)
        hi = np.clip(hi, 0, np.array(gt_shape) - 1)
        mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = 1
    return mask


def _box_label_to_color(label: int | None) -> str:
    return "green" if int(label) == 1 else "red"


def _prompt_box_3d_mask(prompt: Any, shape: tuple[int, int, int]) -> np.ndarray:
    boxes = _iter_unified_boxes(prompt)
    volume_boxes = [(box, label) for box, label in boxes if int(box[0, 0]) != int(box[0, 1])]
    if not volume_boxes:
        return np.zeros(shape, dtype=np.uint8)
    return _boxes_to_mask(volume_boxes, shape)


def _set_prompt_box_3d_layer(
    viewer: napari.Viewer,
    layer_name: str,
    prompt: Any,
    gt_layer: Labels,
) -> None:
    volume_boxes = [
        (box, label)
        for box, label in _iter_unified_boxes(prompt)
        if int(box[0, 0]) != int(box[0, 1])
    ]
    if not volume_boxes and layer_name not in viewer.layers:
        return
    data = (
        _boxes_to_mask(volume_boxes, tuple(gt_layer.data.shape))
        if volume_boxes
        else np.zeros(tuple(gt_layer.data.shape), dtype=np.uint8)
    )
    color_name = _box_label_to_color(volume_boxes[0][1] if volume_boxes else 1)
    _set_or_add_labels_layer(
        viewer,
        layer_name,
        data,
        gt_layer,
        color={0: "transparent", 1: color_name},
    )
    layer = viewer.layers[layer_name]
    layer.opacity = 0.35


def _set_prompt_boxes_2d_layer(
    viewer: napari.Viewer,
    layer_name: str,
    prompt: Any,
    gt_layer: Labels,
) -> None:
    layer_xform = {
        "scale": gt_layer.scale,
        "translate": gt_layer.translate,
        "rotate": gt_layer.rotate,
        "shear": gt_layer.shear,
        "affine": gt_layer.affine,
        "units": gt_layer.units,
    }
    boxes = _iter_unified_boxes(prompt)
    polys = _boxes_to_polygons(boxes)
    edge_colors = [_box_label_to_color(label) for _, label in boxes]
    if layer_name in viewer.layers:
        layer = viewer.layers[layer_name]
        layer.data = polys
        if polys:
            layer.edge_color = edge_colors
        return
    if not polys:
        return
    viewer.add_shapes(
        polys,
        shape_type="polygon",
        edge_color=edge_colors,
        face_color="transparent",
        edge_width=2,
        name=layer_name,
        **layer_xform,
    )


def _set_or_add_labels_layer(
    viewer: napari.Viewer,
    name: str,
    data: np.ndarray,
    template_layer: Labels,
    color: dict[int, str] | None = None,
) -> None:
    def _apply_color(layer: Labels, cmap: dict[int, str] | None) -> None:
        if cmap is None:
            return
        rgba_map = {
            int(k): (
                (0.0, 0.0, 0.0, 0.0)
                if v == "transparent"
                else {
                    "red": (1.0, 0.0, 0.0, 1.0),
                    "green": (0.0, 1.0, 0.0, 1.0),
                    "blue": (0.0, 0.0, 1.0, 1.0),
                    "orange": (1.0, 0.55, 0.0, 1.0),
                    "cyan": (0.0, 1.0, 1.0, 1.0),
                    "lime": (0.0, 1.0, 0.0, 1.0),
                }.get(v, (0.0, 0.0, 1.0, 1.0))
            )
            for k, v in cmap.items()
        }
        if hasattr(layer, "show_selected_label"):
            layer.show_selected_label = False
        if hasattr(layer, "color_mode"):
            layer.color_mode = "direct"
        if hasattr(layer, "color"):
            try:
                layer.color = rgba_map
            except Exception:
                layer.color = cmap

    if name in viewer.layers:
        layer = viewer.layers[name]
        layer.data = data
        _apply_color(layer, color)
        return
    layer = viewer.add_labels(
        data,
        name=name,
        scale=template_layer.scale,
        translate=template_layer.translate,
        rotate=template_layer.rotate,
        shear=template_layer.shear,
        affine=template_layer.affine,
        units=template_layer.units,
    )
    _apply_color(layer, color)


def _deform_mask(
    mask: np.ndarray,
    amount: int = 4,
    seed: int | None = None,
    spacing: tuple[float, float, float] | None = None,
) -> np.ndarray:
    mask_bool = mask.astype(bool)
    if mask_bool.sum() == 0:
        return mask_bool.astype(np.uint8)

    rng = np.random.RandomState(seed)
    amount = max(1, int(amount))
    out = mask_bool.copy()
    shape = out.shape

    band_w = max(2, amount)
    outer = ndi.binary_dilation(mask_bool, iterations=band_w)
    inner = ndi.binary_erosion(mask_bool, iterations=band_w)
    boundary_band = outer ^ inner

    fn_candidates = np.argwhere(boundary_band & out)
    # Bias FP centers slightly inside the object so stamped regions create
    # more realistic outward bulges instead of detached outside blobs.
    inner_band = out & ~ndi.binary_erosion(out, iterations=max(1, band_w // 2))
    fp_candidates = np.argwhere(inner_band)
    if len(fn_candidates) == 0 and len(fp_candidates) == 0:
        return out.astype(np.uint8)

    n_fn = 2
    n_fp = 2

    fn_centers = []
    fp_centers = []
    if len(fn_candidates) > 0:
        fn_pick = min(n_fn, len(fn_candidates))
        fn_idx = rng.choice(len(fn_candidates), size=fn_pick, replace=False)
        fn_centers = [fn_candidates[i] for i in fn_idx]
    if len(fp_candidates) > 0:
        fp_pick = min(n_fp, len(fp_candidates))
        fp_idx = rng.choice(len(fp_candidates), size=fp_pick, replace=False)
        fp_centers = [fp_candidates[i] for i in fp_idx]

    def _stamp_ellipsoid(center: np.ndarray, radii: tuple[int, int, int], value: bool) -> None:
        cz, cy, cx = int(center[0]), int(center[1]), int(center[2])
        rz, ry, rx = radii
        z0 = max(0, cz - rz)
        z1 = min(shape[0], cz + rz + 1)
        y0 = max(0, cy - ry)
        y1 = min(shape[1], cy + ry + 1)
        x0 = max(0, cx - rx)
        x1 = min(shape[2], cx + rx + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            return
        zz, yy, xx = np.ogrid[z0:z1, y0:y1, x0:x1]
        ez = ((zz - cz) / float(max(1, rz))) ** 2
        ey = ((yy - cy) / float(max(1, ry))) ** 2
        ex = ((xx - cx) / float(max(1, rx))) ** 2
        ell = (ez + ey + ex) <= 1.0
        patch = out[z0:z1, y0:y1, x0:x1]
        patch[ell] = value
        out[z0:z1, y0:y1, x0:x1] = patch

    if spacing is None:
        spacing_arr = np.ones(3, dtype=np.float32)
    else:
        spacing_arr = np.asarray(spacing, dtype=np.float32)
        if spacing_arr.shape[0] != 3:
            spacing_arr = np.ones(3, dtype=np.float32)
    spacing_arr = np.maximum(spacing_arr, 1e-6)

    r_min = max(6, amount * 3)
    r_max = max(r_min + 2, amount * 5)

    for c in fn_centers:
        base_r_phys = float(rng.randint(r_min, r_max + 1))
        phys_jitter = rng.uniform(0.95, 1.05, size=3).astype(np.float32)
        radii_vox = np.maximum(
            1,
            np.round((base_r_phys * phys_jitter) / spacing_arr).astype(int),
        )
        radii = (int(radii_vox[0]), int(radii_vox[1]), int(radii_vox[2]))
        _stamp_ellipsoid(c, radii, value=False)

    for c in fp_centers:
        base_r_phys = float(rng.randint(r_min, r_max + 1))
        phys_jitter = rng.uniform(0.95, 1.05, size=3).astype(np.float32)
        radii_vox = np.maximum(
            1,
            np.round((base_r_phys * phys_jitter) / spacing_arr).astype(int),
        )
        radii = (int(radii_vox[0]), int(radii_vox[1]), int(radii_vox[2]))
        _stamp_ellipsoid(c, radii, value=True)

    return out.astype(np.uint8)


def _dummy_prediction(
    gt_binary: np.ndarray,
    amount: int,
    seed: int | None,
    spacing: tuple[float, float, float] | None = None,
) -> np.ndarray:
    return _deform_mask(gt_binary.astype(np.uint8), amount=amount, seed=seed, spacing=spacing)


def main(label_layer: str | None = None) -> None:
    viewer = napari.Viewer(title="interbench interactive prompt simulator")
    strategy_names = sorted(INTERACTIVE_STRATEGIES.keys())

    @magicgui(
        call_button="Generate Interactions",
        gt_layer={"label": "GT labels layer"},
        pred_layer={"label": "Prediction layer"},
        label_value={"label": "GT label ID", "min": 0, "step": 1},
        strategy_name={
            "widget_type": ComboBox,
            "choices": strategy_names,
            "label": "Interactive strategy",
        },
        use_seed={"label": "Use seed"},
        seed={"label": "Seed", "step": 1},
    )
    def interactive_widget(
        gt_layer: Labels,
        pred_layer: Labels | None = None,
        label_value: int = 1,
        strategy_name: str = strategy_names[0] if strategy_names else "",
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

        initial_prompt = strategy.generate(gt_binary, seed=seed_arg)

        if pred_layer is None:
            pred = _dummy_prediction(
                gt_binary,
                amount=4,
                seed=seed_arg,
                spacing=tuple(float(x) for x in gt_layer.scale),
            ).astype(np.uint8)
        else:
            pred_data = np.asarray(pred_layer.data)
            if pred_data.shape != gt_data.shape:
                raise ValueError(
                    f"Prediction shape {pred_data.shape} does not match GT shape {gt_data.shape}."
                )
            pred = (pred_data == int(label_value)).astype(np.uint8)

        correction_prompt = strategy.generate_correction(pred=pred, gt=gt_binary, seed=seed_arg)

        if auto_reset_checkbox.value:
            _reset_prompt_layers(viewer)
        _set_prompt_points_layer(viewer, "prompt_initial_interaction", initial_prompt, gt_layer)
        _set_prompt_points_layer(
            viewer, "prompt_correction_interaction", correction_prompt, gt_layer
        )
        _set_prompt_box_3d_layer(viewer, "prompt_initial_box_3d", initial_prompt, gt_layer)
        _set_prompt_box_3d_layer(viewer, "prompt_correction_box_3d", correction_prompt, gt_layer)
        _set_prompt_boxes_2d_layer(viewer, "prompt_initial_boxes_2d", initial_prompt, gt_layer)
        _set_prompt_boxes_2d_layer(
            viewer, "prompt_correction_boxes_2d", correction_prompt, gt_layer
        )

    generate_deformed_mask_button = PushButton(text="Generate Deformed Mask")

    def _on_generate_deformed_mask_clicked(event=None) -> None:
        gt_layer = interactive_widget.gt_layer.value
        if gt_layer is None:
            raise ValueError("Please select a GT labels layer.")
        gt_data = np.asarray(gt_layer.data)
        if gt_data.ndim != 3:
            raise ValueError(f"Expected a 3D labels layer, got shape {gt_data.shape}.")
        label_value = int(interactive_widget.label_value.value)
        gt_binary = (gt_data == label_value).astype(np.uint8)
        if gt_binary.sum() == 0:
            raise ValueError(f"Label {label_value} is empty in layer '{gt_layer.name}'.")

        # Always generate a fresh randomized deformation on each click.
        seed_arg = None
        deformed = _dummy_prediction(
            gt_binary=gt_binary,
            amount=4,
            seed=seed_arg,
            spacing=tuple(float(x) for x in gt_layer.scale),
        ).astype(np.uint8)
        pred_name = "deformed_prediction"
        _set_or_add_labels_layer(
            viewer,
            pred_name,
            deformed,
            gt_layer,
            color={1: "blue"},
        )
        pred_layer = viewer.layers[pred_name]
        if hasattr(pred_layer, "colormap"):
            pred_layer.colormap = {None: (0.0, 0.0, 0.0, 0.0), 1: (0.2, 0.6, 1.0, 1.0)}
        interactive_widget.pred_layer.value = pred_layer

    generate_deformed_mask_button.changed.connect(_on_generate_deformed_mask_clicked)

    auto_reset_checkbox = CheckBox(text="Auto reset", value=True)
    reset_prompt_button = PushButton(text="Reset Prompt Layers")
    reset_controls = Container(
        widgets=[auto_reset_checkbox, reset_prompt_button],
        layout="horizontal",
    )

    def _on_reset_button_clicked(event=None) -> None:
        _reset_prompt_layers(viewer)

    reset_prompt_button.changed.connect(_on_reset_button_clicked)
    interactive_widget.insert(1, generate_deformed_mask_button)
    try:
        reset_controls.native.layout().setContentsMargins(0, 0, 0, 0)
        interactive_widget.native.layout().setContentsMargins(0, 0, 0, 0)
        call_btn_native = interactive_widget.call_button.native
        call_btn_idx = interactive_widget.native.layout().indexOf(call_btn_native)
        if call_btn_idx >= 0:
            interactive_widget.native.layout().insertWidget(call_btn_idx, reset_controls.native)
        else:
            interactive_widget.append(reset_controls)
    except Exception:
        interactive_widget.append(reset_controls)

    from vidata.io import load_sitk

    data, meta = load_sitk(label_layer)
    data = data == 1
    formatted_meta = format_metadata(meta)
    gt_layer = viewer.add_labels(data, name="Segmentation", **formatted_meta)
    if hasattr(gt_layer, "color"):
        gt_layer.color = {1: "orange"}
        if hasattr(gt_layer, "color_mode"):
            gt_layer.color_mode = "direct"
        if hasattr(gt_layer, "show_selected_label"):
            gt_layer.show_selected_label = False
    viewer.window.add_dock_widget(
        interactive_widget, area="right", name="Interactive Prompt Simulator"
    )
    try:
        interactive_widget.native.setMaximumWidth(280)
    except Exception:
        pass
    napari.run()


if __name__ == "__main__":
    label_layer = (
        "/path/to/demo_data/AbdominalOrganSegmentation_img0004_labels.nii.gz"
    )
    main(label_layer)
