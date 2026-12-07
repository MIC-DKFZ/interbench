"""nnInteractive wrapper: 3D, with points, boxes, lassos and scribbles on any slice."""

from __future__ import annotations

import inspect

import numpy as np
import torch

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

from nnInteractive.inference.inference_session import nnInteractiveInferenceSession


@register_model
class nnInteractiveModel(InteractiveModel):
    name = "nninteractive"
    dim = 3
    supported_prompt_types = {"points", "boxes", "lasso", "scribble"}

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
        # nnInteractive >= 2.2 warms up here (torch.compile, cuDNN autotuning). No first-use cost is left in the timed
        # calls of the first target, so this wrapper needs no benchmark warm-up.
        session.initialize_from_trained_model_folder(str(self.checkpoint_path))
        self.model = session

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

    def _add_points(self, prompt: Prompt) -> bool:
        n_points = len(prompt.points)
        new_points = prompt.points[self._n_points_added :]
        new_labels = prompt.point_labels[self._n_points_added :]

        # Only the points added since the last step. nnInteractive centres a prediction on the interaction added
        # last. A step with several points (paired clicks: one positive and one negative) adds its negative points
        # first, so that its one prediction is centred on the positive click, i.e. on the missed part of the object.
        # Steps with a single point are unaffected.
        for i in sorted(range(len(new_labels)), key=lambda i: new_labels[i] == 1):  # stable: negatives first
            self.model.add_point_interaction(
                new_points[i].astype(int), include_interaction=(new_labels[i] == 1), run_prediction=False
            )
        self._n_points_added = n_points
        return len(new_points) > 0

    def _add_boxes(self, prompt: Prompt) -> bool:
        n_boxes = len(prompt.boxes)

        new_boxes = prompt.boxes[self._n_boxes_added :]
        new_labels = prompt.box_labels[self._n_boxes_added :]

        for box, lbl in zip(new_boxes, new_labels):
            # interbench boxes have inclusive ends, nnInteractive's are half-open
            box_prompt = [
                [box[0][0], box[0][1] + 1],
                [box[1][0], box[1][1] + 1],
                [box[2][0], box[2][1] + 1],
            ]

            self.model.add_bbox_interaction(
                box_prompt, include_interaction=(lbl == 1), run_prediction=False
            )
        self._n_boxes_added = n_boxes
        return len(new_boxes) > 0

    def _add_image_prompts(self, prompt: Prompt) -> bool:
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
        self._n_masks_added = n_masks
        return len(new_masks) > 0

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        """Add the interactions of this step (boxes, points, then lassos and scribbles), then predict once."""
        added = False
        if prompt.has_boxes:
            added |= self._add_boxes(prompt)
        if prompt.has_points:
            added |= self._add_points(prompt)
        if prompt.has_image_prompts:
            added |= self._add_image_prompts(prompt)
        if added:
            self.model._predict()
        return self.model.target_buffer, None


@register_model
class nnInteractiveModel3DBBox(nnInteractiveModel):
    """The nnInteractive variant trained for 3D bounding boxes only (its interaction channels encode 3D boxes)."""

    name = "nninteractive_3dbbox"
    dim = 3
    supported_prompt_types = {"boxes"}


@register_model
class nnInteractiveModelV1(nnInteractiveModel):
    """nnInteractive v1.0, the first public release, which Archit et al. used as their nnInteractive baseline (the
    paper's pre-release model). Same wrapper and timing as ``nninteractive`` (v2.0)."""

    name = "nninteractive_v1"
