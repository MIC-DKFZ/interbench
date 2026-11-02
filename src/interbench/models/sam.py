"""SAM (Segment Anything) wrapper — 2D, slice-by-slice inference.

Multimask policy: ``multimask_output=True`` + argmax of the predicted IoU is used only for
an ambiguous prompt, i.e. a single click without a box on the slice.  For all other prompts
(several clicks, a box, box + clicks) ``multimask_output=False`` is used and the single
returned mask is taken.  Upstream: segment-anything ``segment_anything/predictor.py``
``predict`` docstring L115-120 ("For ambiguous input prompts (such as a single click), this
will often produce better masks ... For non-ambiguous prompts, such as multiple input
prompts, multimask_output=False can give better results."),
``notebooks/predictor_example.ipynb`` (single point: ``multimask_output=True``; points with
``mask_input``, box, box + point: ``multimask_output=False``) and the SAM paper (Kirillov et
al. 2023, App. A: three masks are predicted only for a single, ambiguous prompt; with more
than one prompt a fourth, single output mask is returned).

The low-res logits of the returned mask are fed back as ``mask_input`` in the next step.
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import resize, to_pil_image

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt


class _ResizeLongestSide:
    """Re-implementation of SAM's ``ResizeLongestSide`` transform."""

    def __init__(self, target_length: int):
        self.target_length = target_length

    def _target_size(self, h: int, w: int) -> tuple[int, int]:
        scale = self.target_length / max(h, w)
        nh = int(h * scale + 0.5)
        nw = int(w * scale + 0.5)
        return nh, nw

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        target = self._target_size(image.shape[0], image.shape[1])
        return np.array(resize(to_pil_image(image), target))

    def apply_coords(self, coords_jk: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
        """Scale (j, k) coords from *orig_hw* to the resized space."""
        oh, ow = orig_hw
        nh, nw = self._target_size(oh, ow)
        coords = coords_jk.copy().astype(float)
        coords[..., 0] = coords[..., 0] * (nh / oh)
        coords[..., 1] = coords[..., 1] * (nw / ow)
        return coords


@register_model
class SAMModel(InteractiveModel):
    name = "sam"
    dim = 2
    supported_prompt_types = {"points", "boxes"}

    def _load_model(self) -> None:
        from interbench.models.utils.SAMMed3D_segment_anything import sam_model_registry  # type: ignore

        args = Namespace()
        args.image_size = 1024
        args.sam_checkpoint = str(self.checkpoint_path)
        args.model_type = "vit_h"
        self.model = sam_model_registry["vit_h"](args).to(self.device)
        self.model.eval()
        self._resize = _ResizeLongestSide(self.model.image_encoder.img_size)
        self._pixel_mean = self.model.pixel_mean
        self._pixel_std = self.model.pixel_std

    # ------------------------------------------------------------------ #

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image  # (D, H, W) canonical
        self._shape = image.shape
        self._embeddings: dict[int, torch.Tensor] = {}
        # Global intensity clipping (0.5–99.5 percentile)
        lo, hi = np.percentile(image, 0.5), np.percentile(image, 99.5)
        self._img = np.clip(self._img, lo, hi)
        self._lo, self._hi = lo, hi

    def _debug_napari(self, prompt: Prompt, seg: np.ndarray, logits: dict[int, np.ndarray]) -> None:
        """Open a quick napari viewer with image, prompts, and prediction."""
        try:
            import napari  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "napari is required for debug visualization. Install with `pip install napari pyqt5`."
            ) from exc

        D, H, W = self._shape
        viewer = napari.Viewer(title="interbench.sam debug")
        viewer.add_image(
            self._img.astype(np.float32),
            name="image",
            colormap="gray",
            contrast_limits=(float(self._lo), float(self._hi)),
        )
        viewer.add_labels(seg.astype(np.uint8), name="seg")

        if prompt.has_points and prompt.point_labels is not None:
            pts = prompt.points.astype(float)
            labels = prompt.point_labels.astype(int)
            fg = pts[labels == 1]
            bg = pts[labels == 0]
            if len(fg) > 0:
                viewer.add_points(fg, name="points_fg", ndim=3, size=8, face_color="lime")
            if len(bg) > 0:
                viewer.add_points(bg, name="points_bg", ndim=3, size=8, face_color="red")

        if prompt.has_boxes:
            polys = []
            for box in np.asarray(prompt.boxes, dtype=float):
                if box[0, 0] != box[0, 1]:
                    continue
                s = int(box[0, 0])
                jmin, jmax = box[1]
                kmin, kmax = box[2]
                polys.append(
                    np.array(
                        [
                            [s, jmin, kmin],
                            [s, jmin, kmax],
                            [s, jmax, kmax],
                            [s, jmax, kmin],
                        ],
                        dtype=float,
                    )
                )
            if polys:
                viewer.add_shapes(
                    polys,
                    shape_type="polygon",
                    name="boxes_2d",
                    edge_color="yellow",
                    face_color="transparent",
                    edge_width=2,
                )

        if logits:
            prob = np.zeros((D, H, W), dtype=np.float32)
            for s, low_res_prob in logits.items():
                lr_t = torch.as_tensor(low_res_prob, dtype=torch.float32)[None, None]
                prob[s] = (
                    F.interpolate(
                        lr_t,
                        size=(H, W),
                        mode="bilinear",
                        align_corners=False,
                    )
                    .squeeze()
                    .cpu()
                    .numpy()
                )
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

    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, dict]:
        D, H, W = self._shape
        orig_hw = (H, W)
        seg = np.zeros((D, H, W), dtype=np.uint8)
        slices = prompt.slices_with_prompts()
        mask_dict = prompt.mask if isinstance(prompt.mask, dict) else {}
        slice_low_res: dict[int, torch.Tensor] = {}

        for s in slices:
            # ---- encode slice ----
            if s not in self._embeddings:
                sl = self._img[s]
                sl_norm = np.round((sl - self._lo) / (self._hi - self._lo + 1e-10) * 255).astype(
                    np.uint8
                )
                sl_rgb = np.repeat(sl_norm[..., None], 3, axis=-1)
                sl_resized = self._resize.apply_image(sl_rgb)
                sl_t = (
                    torch.as_tensor(sl_resized, device=self.device)
                    .permute(2, 0, 1)
                    .contiguous()[None]
                )
                input_size = tuple(sl_t.shape[-2:])
                sl_t = (sl_t - self._pixel_mean) / self._pixel_std
                pad_h = self.model.image_encoder.img_size - sl_t.shape[-2]
                pad_w = self.model.image_encoder.img_size - sl_t.shape[-1]
                sl_t = F.pad(sl_t, (0, pad_w, 0, pad_h))
                embedding = self.model.image_encoder(sl_t)
                self._embeddings[s] = embedding.cpu()
            else:
                embedding = self._embeddings[s].to(self.device)
                nh, nw = self._resize._target_size(H, W)
                input_size = (nh, nw)

            # ---- build per-slice prompts ----
            pt_arg = None
            box_arg = None

            if prompt.has_points:
                mask = prompt.points[:, 0].astype(int) == s
                if mask.any():
                    jk = prompt.points[mask][:, 1:3].astype(float)  # (N, 2): j, k
                    jk_resized = self._resize.apply_coords(jk, orig_hw)
                    # SAM expects (x, y) = (k, j)
                    xy = jk_resized[:, ::-1].copy()
                    coords_t = torch.as_tensor(xy, dtype=torch.float, device=self.device)[None]
                    labels_t = torch.as_tensor(
                        prompt.point_labels[mask], dtype=torch.int, device=self.device
                    )[None]
                    pt_arg = (coords_t, labels_t)

            if prompt.has_boxes:
                slice_boxes = []
                for box in np.asarray(prompt.boxes):
                    if box[0, 0] != box[0, 1]:
                        continue
                    if int(box[0, 0]) != s:
                        continue
                    slice_boxes.append(box)

                if slice_boxes:
                    # One box per slice: the newest box on this slice.
                    box = np.asarray(slice_boxes[-1], dtype=float)
                    jmin, jmax = box[1]
                    kmin, kmax = box[2]
                    corners_jk = np.array([[jmin, kmin], [jmax, kmax]], dtype=float)
                    corners_resized = self._resize.apply_coords(corners_jk, orig_hw)
                    # SAM expects (x1, y1, x2, y2) = (kmin, jmin, kmax, jmax)
                    box_arg = torch.as_tensor(
                        [
                            corners_resized[0, 1],
                            corners_resized[0, 0],
                            corners_resized[1, 1],
                            corners_resized[1, 0],
                        ],
                        dtype=torch.float,
                        device=self.device,
                    )[None]


            # Ambiguous prompt (a single click, no box) -> three masks + predicted IoU;
            # otherwise a single mask (predictor.py docstring L115-120).
            multimask = box_arg is None and pt_arg is not None and pt_arg[0].shape[1] == 1

            # ---- segment ----
            emb = self._embeddings[s].to(self.device) if s in self._embeddings else embedding
            mask_input = None
            if s in mask_dict:
                mask_input = torch.from_numpy(mask_dict[s]).to(self.device).float()
                if mask_input.ndim == 2:
                    mask_input = mask_input[None, None]
            sparse, dense = self.model.prompt_encoder(
                points=pt_arg, boxes=box_arg, masks=mask_input
            )
            low_res, iou_pred = self.model.mask_decoder(
                image_embeddings=emb,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=multimask,
            )
            best_idx = iou_pred[0].argmax() if multimask else 0
            best_mask = low_res[0, best_idx]
            slice_low_res[s] = best_mask.detach()

            # ---- upsample ----
            mask_full = F.interpolate(
                best_mask[None, None],
                (self.model.image_encoder.img_size, self.model.image_encoder.img_size),
                mode="bilinear",
                align_corners=False,
            )[..., : input_size[0], : input_size[1]]
            mask_orig = F.interpolate(mask_full, orig_hw, mode="bilinear", align_corners=False)
            seg[s] = (mask_orig.squeeze().cpu().numpy() > 0).astype(np.uint8)

        logits = {k: v.squeeze().cpu().numpy() for k, v in slice_low_res.items()}
        # Quick local debug viewer: uncomment when needed.
        # self._debug_napari(prompt=prompt, seg=seg, logits=logits)
        return seg, logits
