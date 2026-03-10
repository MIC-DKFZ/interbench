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
from interbench.prompts.types import Prompt


@register_model
class nnInteractiveModel(InteractiveModel):
    name = "nninteractive"
    dim = 3
    supported_prompt_types = {"points", "boxes_3d", "mask"}

    def _load_model(self) -> None:
        from nnunetv2.inference.nnInteractive.interactive_inference import nnInteractiveInferenceSession

        session = nnInteractiveInferenceSession(
            device=torch.device(self.device),
            use_torch_compile=False,
            torch_n_threads=16,
        )
        session.initialize_from_trained_model_folder(
            str(self.checkpoint_path), 0, "checkpoint_final.pth"
        )
        self.model = session

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self.model.reset_interactions()
        self._orig_shape = image.shape
        self._affine = affine if affine is not None else np.eye(4)

        img_data = image
        if img_data.ndim == 3:
            img_data = img_data[None]  # add channel dim

        self.model.set_image(img_data, {"spacing": spacing.tolist()})
        self.model.set_target_buffer(np.zeros(image.shape, dtype=np.uint8))

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> np.ndarray:
        # Determine interaction type
        if prompt.has_boxes_3d:
            bb_min, bb_max = prompt.boxes_3d
            box_prompt = [
                [int(bb_min[0]), int(bb_max[0]) + 1],
                [int(bb_min[1]), int(bb_max[1]) + 1],
                [int(bb_min[2]), int(bb_max[2]) + 1],
            ]
            self.model.add_bbox_interaction(box_prompt, include_interaction=True)

        elif prompt.has_points:
            n_points = len(prompt.points)
            # If many points → likely a scribble
            if n_points >= 3:
                # Treat as scribble
                scribble = np.zeros(self._orig_shape, dtype=np.uint8)
                for pt in prompt.points:
                    idx = tuple(pt.astype(int))
                    if all(0 <= idx[d] < self._orig_shape[d] for d in range(3)):
                        scribble[idx] = 1
                # Light dilation on each affected slice (axis 2 = last axis)
                z_min = prompt.points[:, 2].min().astype(int)
                z_max = prompt.points[:, 2].max().astype(int)
                selem = np.ones((2, 2))
                for z in range(z_min, z_max + 1):
                    scribble[:, :, z] = binary_dilation(scribble[:, :, z], selem)
                self.model.add_scribble_interaction(scribble, include_interaction=True)
                # Clear outside scribble slices for fair comparison
                self.model.target_buffer[:, :, :z_min] = 0
                self.model.target_buffer[:, :, z_max + 1:] = 0
            else:
                # Regular point interaction
                for pt, lbl in zip(prompt.points, prompt.point_labels):
                    self.model.add_point_interaction(
                        pt.astype(int), include_interaction=(lbl == 1)
                    )

        return np.copy(self.model.target_buffer).astype(np.uint8)
