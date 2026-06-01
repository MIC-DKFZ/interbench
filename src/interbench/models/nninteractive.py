"""nnInteractive wrapper — 3D, supports points, boxes, scribbles."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from skimage.morphology import binary_dilation

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

from nnInteractive.inference.inference_session import nnInteractiveInferenceSession


@register_model
class nnInteractiveModel(InteractiveModel):
    name = "nninteractive"
    dim = 3
    supported_prompt_types = {"points", "boxes_2d", "mask"}

    def _load_model(self) -> None:
        session = nnInteractiveInferenceSession(
            device=torch.device(self.device),
            use_torch_compile=False,
            verbose=False,
            torch_n_threads=16,
            do_autozoom=True,  # Enables AutoZoom for better patching
        )
        session.initialize_from_trained_model_folder(str(self.checkpoint_path))
        self.model = session

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self.model.reset_interactions()
        self._orig_shape = image.shape
        self._image = image
        self._affine = affine if affine is not None else np.eye(4)
        self._n_points_added = 0
        self._box_added = False

        img_data = image
        if img_data.ndim == 3:
            img_data = img_data[None]  # add channel dim

        self.model.set_image(img_data, {"spacing": spacing.tolist()})
        self.model.set_target_buffer(np.zeros(image.shape, dtype=np.uint8))

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        # 3D box
        if prompt.has_boxes_3d and not self._box_added:
            bb_min, bb_max = prompt.boxes_3d
            box_prompt = [
                [int(bb_min[0]), int(bb_max[0]) + 1],
                [int(bb_min[1]), int(bb_max[1]) + 1],
                [int(bb_min[2]), int(bb_max[2]) + 1],
            ]
            self.model.add_bbox_interaction(box_prompt, include_interaction=True)
            self._box_added = True

        # 2D box → 1-slice-thick 3D box
        if prompt.has_boxes_2d and not self._box_added:
            s, b = next(iter(prompt.boxes_2d.items()))
            jmin, kmin, jmax, kmax = (int(v) for v in b)
            box_prompt = [
                [s, s + 1],
                [jmin, jmax + 1],
                [kmin, kmax + 1],
            ]
            self.model.add_bbox_interaction(box_prompt, include_interaction=True)
            self._box_added = True

        if prompt.has_points:
            n_points = len(prompt.points)
            new_points = prompt.points[self._n_points_added :]
            new_labels = prompt.point_labels[self._n_points_added :]

            # Regular point interactions — only add new ones
            for pt, lbl in zip(new_points, new_labels):
                self.model.add_point_interaction(pt.astype(int), include_interaction=(lbl == 1))
            self._n_points_added = n_points

        seg = np.copy(self.model.target_buffer).astype(np.uint8)
        # Quick local debug viewer: uncomment when needed.
        # self._debug_napari(prompt=prompt, seg=seg)
        return seg, None

    def _debug_napari(self, prompt: Prompt, seg: np.ndarray) -> None:
        """Open a quick napari viewer with image, prompts, and prediction."""
        try:
            import napari  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "napari is required for debug visualization. Install with `pip install napari pyqt5`."
            ) from exc

        viewer = napari.Viewer(title="interbench.nninteractive debug")
        viewer.add_image(self._image.astype(np.float32), name="image", colormap="gray")
        viewer.add_labels(seg.astype(np.uint8), name="seg")

        if prompt.has_points and prompt.point_labels is not None:
            pts = np.asarray(prompt.points, dtype=float)
            lbs = np.asarray(prompt.point_labels, dtype=int)
            fg = pts[lbs == 1]
            bg = pts[lbs == 0]
            if len(fg) > 0:
                viewer.add_points(fg, name="points_fg", ndim=3, size=8, face_color="lime")
            if len(bg) > 0:
                viewer.add_points(bg, name="points_bg", ndim=3, size=8, face_color="red")

        box_center_slice = None
        if prompt.has_boxes_3d:
            bb_min, bb_max = prompt.boxes_3d
            lo = np.minimum(bb_min, bb_max).astype(int)
            hi = np.maximum(bb_min, bb_max).astype(int)
            lo = np.clip(lo, 0, np.array(self._orig_shape) - 1)
            hi = np.clip(hi, 0, np.array(self._orig_shape) - 1)
            box_mask = np.zeros(self._orig_shape, dtype=np.uint8)
            box_mask[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = 1
            viewer.add_labels(box_mask, name="box_3d")
            box_center_slice = int((lo[0] + hi[0]) // 2)

        if prompt.has_boxes_2d:
            polys = [
                np.array(
                    [[s, jmin, kmin], [s, jmin, kmax], [s, jmax, kmax], [s, jmax, kmin]],
                    dtype=float,
                )
                for s, box in sorted(prompt.boxes_2d.items())
                for jmin, kmin, jmax, kmax in [np.asarray(box, dtype=float)]
            ]
            if polys:
                viewer.add_shapes(
                    polys,
                    shape_type="polygon",
                    name="boxes_2d",
                    edge_color="yellow",
                    face_color="transparent",
                    edge_width=2,
                )
                if box_center_slice is None:
                    box_center_slice = int(next(iter(prompt.boxes_2d)))

        if (
            prompt.has_mask
            and isinstance(prompt.mask, np.ndarray)
            and prompt.mask.shape == self._orig_shape
        ):
            viewer.add_image(
                prompt.mask.astype(np.float32),
                name="prompt_mask",
                colormap="magma",
                opacity=0.35,
            )

        slices = prompt.slices_with_prompts()
        if len(slices) > 0:
            viewer.dims.set_point(0, int(slices[0]))
        elif box_center_slice is not None:
            viewer.dims.set_point(0, box_center_slice)

        napari.run()
