"""nnInteractive wrapper — 3D, supports points, boxes, scribbles."""

from __future__ import annotations

import inspect

import numpy as np
import torch

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.masks.mask_prompts import LassoPrompt, ScribblePrompt
from interbench.prompts.prompt_types import Prompt

from nnInteractive.inference.inference_session import nnInteractiveInferenceSession


def iter_boxes_from_ends(boxes_2d):
    items = sorted(boxes_2d.items())
    left = 0
    right = len(items) - 1

    while left <= right:
        yield items[left]

        if left != right:
            yield items[right]

        left += 1
        right -= 1


@register_model
class nnInteractiveModel(InteractiveModel):
    name = "nninteractive"
    dim = 3
    supported_prompt_types = {"points", "boxes", "mask", "lasso", "scribble"}

    def _load_model(self) -> None:
        # Undo state is saved on every interaction, partly inside the timed calls; the benchmark never undoes.
        undo_switch = "enable_undo" in inspect.signature(nnInteractiveInferenceSession).parameters
        session = nnInteractiveInferenceSession(
            device=torch.device(self.device),
            use_torch_compile=True,
            torch_n_threads=8,
            verbose=False,
            do_autozoom=True,
            interactions_storage="tensor",
            **({"enable_undo": False} if undo_switch else {}),
        )
        if not undo_switch:
            # nnInteractive 2.4 has no switch: it snapshots the whole session state before each
            # interaction and again in a background thread after each prediction.
            session._snapshot_state = lambda: None
            session.supports_undo = False
        # nnInteractive >= 2.2 warms the network up here (torch.compile, cuDNN autotuning)
        session.initialize_from_trained_model_folder(str(self.checkpoint_path))
        self.model = session

    def warmup(self) -> None:
        """Dummy targets through every interaction type the benchmark uses (click, second click, box, lasso,
        scribble), so that one-off costs of the set_image / interaction path (kernel loading, buffers, threads)
        do not land in a timed call; the network itself is warmed up by the session."""
        rng = np.random.default_rng(0)
        dummy = rng.normal(0.0, 1.0, (48, 160, 160)).astype(np.float32)
        obj = np.zeros(dummy.shape, dtype=np.uint8)
        obj[16:32, 60:100, 60:100] = 1
        dummy += 4.0 * obj
        click = Prompt(points=np.array([[24, 80, 80]]), point_labels=np.array([1]))
        two_clicks = Prompt(points=np.array([[24, 80, 80], [24, 50, 80]]), point_labels=np.array([1, 0]))
        box = Prompt(boxes=np.array([[[24, 24], [60, 99], [60, 99]]]), box_labels=np.array([1]))
        for steps in (
            [click, two_clicks],
            [box],
            [LassoPrompt._generate(obj, axis=0, slice=24)],
            [ScribblePrompt._generate(obj, axis=0, slice=24)],
        ):
            self.set_image(dummy, np.ones(3))
            for prompt in steps:
                self.predict(prompt)

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self.model.reset_interactions()
        self._orig_shape = image.shape
        self._image = image
        self._affine = affine if affine is not None else np.eye(4)
        self._n_points_added = 0
        self._n_boxes_added = 0
        self._n_masks_added = 0

        img_data = image
        if img_data.ndim == 3:
            img_data = img_data[None]  # add channel dim

        self.model.set_image(img_data, {"spacing": spacing.tolist()})
        self.model.set_target_buffer(np.zeros(image.shape, dtype=np.uint8))
        # The session preprocesses the image in a background thread and the first
        # interaction blocks on it. Wait here so that this cost is timed as
        # set_image and not as part of the first prediction.
        self.model._finish_preprocessing_and_initialize_interactions()
        # Refinement planning falls back to the global np.random (nnInteractive/utils/bboxes.py). Reseed per
        # object so that its patch layout does not depend on job sharding, run order or earlier objects.
        np.random.seed(0)

    def _predict_point(self, prompt: Prompt):
        n_points = len(prompt.points)
        new_points = prompt.points[self._n_points_added :]
        new_labels = prompt.point_labels[self._n_points_added :]

        # Regular point interactions — only add new ones
        for pt, lbl in zip(new_points, new_labels):
            self.model.add_point_interaction(
                pt.astype(int), include_interaction=(lbl == 1), run_prediction=False
            )
        self.model._predict()
        self._n_points_added = n_points

    def _predict_box(self, prompt: Prompt):
        n_boxes = len(prompt.boxes)

        new_boxes = prompt.boxes[self._n_boxes_added :]
        new_labels = prompt.box_labels[self._n_boxes_added :]

        for box, lbl in zip(new_boxes, new_labels):
            # assert box[0][0] == box[0][1] # 2D box is expected, but this is not
            box_prompt = [
                [box[0][0], box[0][1] + 1],
                [box[1][0], box[1][1] + 1],
                [box[2][0], box[2][1] + 1],
            ]

            self.model.add_bbox_interaction(
                box_prompt, include_interaction=(lbl == 1), run_prediction=False
            )
        self.model._predict()
        self._n_boxes_added = n_boxes

    def _predict_mask(self, prompt: Prompt):
        """Submit new lasso/scribble image interactions.

        Each ``ImagePrompt`` carries a small binary crop plus a half-open
        ``interaction_bbox`` locating it in the image; one bbox axis has size 1 (the
        interaction's slice plane).  ``label == 1`` (FN) adds foreground, ``0`` (FP)
        removes it.  Only interactions not yet submitted are sent, matching the
        points/boxes accumulation logic.  The generators guarantee every ImagePrompt
        is non-empty (empty lasso/scribble yields an empty ``Prompt``).
        """
        n_masks = len(prompt.image_prompts)
        new_masks = prompt.image_prompts[self._n_masks_added :]
        new_labels = prompt.image_prompt_labels[self._n_masks_added :]

        for ip, lbl in zip(new_masks, new_labels):
            add_fn = (
                self.model.add_lasso_interaction
                if ip.kind == "lasso"
                else self.model.add_scribble_interaction
            )
            add_fn(
                ip.image,
                include_interaction=(lbl == 1),
                run_prediction=False,
                interaction_bbox=ip.bbox,
            )
        self.model._predict()
        self._n_masks_added = n_masks

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        if prompt.has_boxes:
            self._predict_box(prompt)
        if prompt.has_points:
            self._predict_point(prompt)
        if prompt.has_image_prompts:
            self._predict_mask(prompt)

        seg = self.model.target_buffer  # np.copy(self.model.target_buffer).astype(np.uint8)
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

        viewer = napari.Viewer(title="interbench.nninteractivev2 debug")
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


@register_model
class nnInteractiveModel3DBBox(nnInteractiveModel):
    name = "nninteractive_3dbbox"
    dim = 3
    supported_prompt_types = {"points", "boxes", "mask", "lasso", "scribble"}
