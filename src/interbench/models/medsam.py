"""MedSAM wrapper — 2D, slice-by-slice, box-only inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt


@register_model
class MedSAMModel(InteractiveModel):
    name = "medsam"
    dim = 2
    supported_prompt_types = {"boxes_2d"}

    def _load_model(self) -> None:
        from interbench.models.utils.MedSAM_segment_anything import sam_model_registry

        self.model = sam_model_registry["vit_b"](checkpoint=str(self.checkpoint_path))
        self.model = self.model.to(self.device).eval()

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image
        self._shape = image.shape
        self._embeddings: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        D, H, W = self._shape
        seg = np.zeros((D, H, W), dtype=np.uint8)
        slice_probs: dict[int, np.ndarray] = {}
        if not prompt.has_boxes_2d:
            return seg, None

        for s, box in prompt.boxes_2d.items():
            # ---- preprocess slice ----
            sl = self._img[s].copy()
            fg = sl[sl > 0]
            if len(fg) == 0:
                continue
            lo, hi = np.percentile(fg, 0.5), np.percentile(fg, 99.5)
            sl = np.clip(sl, lo, hi)
            sl_rgb = np.repeat(sl[..., np.newaxis], 3, axis=2)
            sl_resized = cv2.resize(sl_rgb, (1024, 1024), interpolation=cv2.INTER_CUBIC)
            sl_resized = (sl_resized - sl_resized.min()) / np.clip(
                sl_resized.max() - sl_resized.min(), 1e-8, None
            )
            sl_t = torch.from_numpy(sl_resized.transpose(2, 0, 1)[None]).float().to(self.device)

            # ---- encode ----
            if s not in self._embeddings:
                self._embeddings[s] = self.model.image_encoder(sl_t).cpu()
            emb = self._embeddings[s].to(self.device)

            # ---- box prompt ----
            # box: (jmin, kmin, jmax, kmax) → scale to 1024
            box_scaled = box.astype(float) / np.array([H, W, H, W]) * 1024
            # MedSAM expects (x1, y1, x2, y2) = (kmin, jmin, kmax, jmax)
            box_1024 = np.array([box_scaled[1], box_scaled[0], box_scaled[3], box_scaled[2]])
            box_t = torch.from_numpy(box_1024).float().unsqueeze(0).unsqueeze(0).to(self.device)

            sparse, dense = self.model.prompt_encoder(points=None, boxes=box_t, masks=None)
            low_res, _ = self.model.mask_decoder(
                image_embeddings=emb,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            mask = torch.sigmoid(low_res)
            mask = F.interpolate(mask, (H, W), mode="bilinear", align_corners=False)
            mask_np = mask.squeeze().cpu().numpy().astype(np.float32)
            slice_probs[s] = mask_np
            seg[s] = (mask_np > 0.5).astype(np.uint8)

        # Quick local debug viewer: uncomment when needed.
        # self._debug_napari(prompt=prompt, seg=seg, probs=slice_probs)
        return seg, None

    def _debug_napari(
        self,
        prompt: Prompt,
        seg: np.ndarray,
        probs: dict[int, np.ndarray] | None = None,
    ) -> None:
        """Open a quick napari viewer with image, box prompts, and prediction."""
        try:
            import napari  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "napari is required for debug visualization. Install with `pip install napari pyqt5`."
            ) from exc

        D, H, W = self._shape
        viewer = napari.Viewer(title="interbench.medsam debug")
        viewer.add_image(self._img.astype(np.float32), name="image", colormap="gray")
        viewer.add_labels(seg.astype(np.uint8), name="seg")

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

        if probs:
            prob = np.zeros((D, H, W), dtype=np.float32)
            for s, p in probs.items():
                prob[s] = p
            viewer.add_image(
                prob,
                name="pred_prob",
                colormap="magma",
                opacity=0.45,
                contrast_limits=(0.0, 1.0),
            )

        slices = prompt.slices_with_prompts()
        if len(slices) > 0:
            viewer.dims.set_point(0, int(slices[0]))
        napari.run()
