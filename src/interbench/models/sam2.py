"""SAM2 (Segment Anything 2) wrapper — 2D, slice-by-slice inference.

Model: SAM 2.1 hiera-large (``facebook/sam2.1-hiera-large`` / ``sam2.1_hiera_large.pt``,
config ``configs/sam2.1/sam2.1_hiera_l.yaml``; sam2 README, "SAM 2.1 checkpoints"), the
current official release and the one ``sam2video`` uses.

Multimask policy: for an ambiguous prompt, i.e. a single click without a box (positive or
negative) on the slice, ``multimask_output=True`` is used and the mask with the highest
predicted IoU is taken.  All other prompts use ``multimask_output=False`` (with the official
dynamic-multimask-via-stability post-processing).  Upstream: sam2
``sam2/sam2_image_predictor.py`` ``SAM2ImagePredictor.predict`` (default
``multimask_output=True``, L243; docstring L261-266: "For ambiguous input prompts (such as a
single click), this will often produce better masks than a single prediction. ... For
non-ambiguous prompts, such as multiple input prompts, multimask_output=False can give better
results.").

The low-res logits of the returned mask are fed back as ``mask_input`` in the next step.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Normalize, Resize, ToTensor

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt


class _SAM2Transforms(nn.Module):
    """Minimal reproduction of SAM2's preprocessing transform."""

    def __init__(self, resolution: int):
        super().__init__()
        self.resolution = resolution
        self.to_tensor = ToTensor()
        self.transforms = torch.jit.script(
            nn.Sequential(
                Resize((resolution, resolution)),
                Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            )
        )

    def __call__(self, x: np.ndarray) -> torch.Tensor:
        return self.transforms(self.to_tensor(x))

    def transform_coords(self, coords: torch.Tensor, orig_hw: tuple[int, int]) -> torch.Tensor:
        h, w = orig_hw
        coords = coords.clone().float()
        coords[..., 0] = coords[..., 0] / w * self.resolution
        coords[..., 1] = coords[..., 1] / h * self.resolution
        return coords

    def transform_boxes(self, boxes: torch.Tensor, orig_hw: tuple[int, int]) -> torch.Tensor:
        return self.transform_coords(boxes.reshape(-1, 2, 2), orig_hw)

    def postprocess_masks(self, masks: torch.Tensor, orig_hw: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(masks.float(), orig_hw, mode="bilinear", align_corners=False)


def _build_sam2(models_root: Path | None, device: str):
    """Build SAM2.1 hiera-large using SAM2's own build helper."""
    from sam2.build_sam import build_sam2  # type: ignore
    from huggingface_hub import hf_hub_download

    ckpt_path = hf_hub_download(
        repo_id="facebook/sam2.1-hiera-large",
        filename="sam2.1_hiera_large.pt",
        cache_dir=str(models_root) if models_root else None,
    )
    return build_sam2(
        config_file="configs/sam2.1/sam2.1_hiera_l.yaml",
        ckpt_path=ckpt_path,
        device=device,
        mode="eval",
        hydra_overrides_extra=[
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
            "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
        ],
    )


@register_model
class SAM2Model(InteractiveModel):
    name = "sam2"
    dim = 2
    supported_prompt_types = {"points", "boxes"}

    def _load_model(self) -> None:
        self.model = _build_sam2(
            self.checkpoint_path.parent if self.checkpoint_path else None, self.device
        )
        self._transforms = _SAM2Transforms(self.model.image_size)
        self._bb_feat_sizes = [(256, 256), (128, 128), (64, 64)]

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image
        self._shape = image.shape
        self._embeddings: dict[int, dict] = {}
        lo, hi = np.percentile(image, 0.5), np.percentile(image, 99.5)
        self._img = np.clip(self._img, lo, hi)
        self._lo, self._hi = lo, hi
        self._orig_hw = (image.shape[1], image.shape[2])

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, dict]:
        D, H, W = self._shape
        orig_hw = self._orig_hw
        seg = np.zeros((D, H, W), dtype=np.uint8)
        slices = prompt.slices_with_prompts()
        mask_dict = prompt.mask if isinstance(prompt.mask, dict) else {}
        slice_low_res: dict[int, torch.Tensor] = {}

        for s in slices:
            # ---- encode ----
            if s not in self._embeddings:
                sl = self._img[s]
                sl_u8 = np.round((sl - self._lo) / (self._hi - self._lo + 1e-10) * 255).astype(
                    np.uint8
                )
                sl_rgb = np.repeat(sl_u8[..., None], 3, axis=-1)
                inp = self._transforms(sl_rgb)[None].to(self.device)
                backbone = self.model.forward_image(inp)
                _, vision_feats, _, _ = self.model._prepare_backbone_features(backbone)
                if self.model.directly_add_no_mem_embed:
                    vision_feats[-1] = vision_feats[-1] + self.model.no_mem_embed
                feats = [
                    f.permute(1, 2, 0).view(1, -1, *fs)
                    for f, fs in zip(vision_feats[::-1], self._bb_feat_sizes[::-1])
                ][::-1]
                features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
                self._embeddings[s] = {
                    "image_embed": features["image_embed"].cpu(),
                    "high_res_feats": [f.cpu() for f in features["high_res_feats"]],
                }

            features = {
                "image_embed": self._embeddings[s]["image_embed"].to(self.device),
                "high_res_feats": [
                    f.to(self.device) for f in self._embeddings[s]["high_res_feats"]
                ],
            }

            # ---- prompts ----
            point_coords, point_labels, boxes = None, None, None
            n_clicks, n_boxes_on_slice = 0, 0

            if prompt.has_points:
                mask = prompt.points[:, 0].astype(int) == s
                if mask.any():
                    jk = prompt.points[mask][:, 1:3].astype(float)
                    # SAM2 expects (x, y) = (k, j)
                    xy = jk[:, ::-1].copy()
                    point_coords = xy
                    point_labels = prompt.point_labels[mask]
                    n_clicks = int(mask.sum())

            if prompt.has_boxes:
                positive_boxes = []
                negative_points = []
                box_labels = (
                    np.asarray(prompt.box_labels, dtype=int)
                    if prompt.box_labels is not None
                    else np.ones(len(prompt.boxes), dtype=int)
                )
                for box, label in zip(np.asarray(prompt.boxes), box_labels):
                    if box[0, 0] != box[0, 1]:
                        continue
                    if int(box[0, 0]) != s:
                        continue

                    jmin, jmax = box[1].astype(float)
                    kmin, kmax = box[2].astype(float)
                    if int(label) == 0:
                        negative_points.append([(kmin + kmax) / 2.0, (jmin + jmax) / 2.0])
                    else:
                        positive_boxes.append([kmin, jmin, kmax, jmax])
                n_boxes_on_slice = len(positive_boxes) + len(negative_points)

                if positive_boxes:
                    boxes = np.asarray(positive_boxes, dtype=float)
                if negative_points:
                    neg_coords = np.asarray(negative_points, dtype=float)
                    neg_labels = np.zeros(len(negative_points), dtype=int)
                    if point_coords is None:
                        point_coords = neg_coords
                        point_labels = neg_labels
                    else:
                        point_coords = np.concatenate([point_coords, neg_coords], axis=0)
                        point_labels = np.concatenate([point_labels, neg_labels], axis=0)

            if point_coords is None and boxes is None:
                continue

            # Ambiguous prompt (a single click, no box) -> three masks + predicted IoU;
            # otherwise a single mask (sam2_image_predictor.py predict docstring L261-266).
            multimask = n_clicks == 1 and n_boxes_on_slice == 0

            # Transform and encode prompts
            concat_points = None

            if point_coords is not None:
                pc = torch.as_tensor(point_coords, dtype=torch.float, device=self.device)
                pc = self._transforms.transform_coords(pc, orig_hw)
                pl = torch.as_tensor(point_labels, dtype=torch.int, device=self.device)
                if pc.ndim == 2:
                    pc, pl = pc[None], pl[None]
                concat_points = (pc, pl)

            if boxes is not None:
                bx = torch.as_tensor(boxes, dtype=torch.float, device=self.device)
                bx = self._transforms.transform_boxes(bx, orig_hw)
                box_coords = bx.reshape(1, -1, 2)
                n_boxes = box_coords.size(1) // 2
                box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=self.device).repeat(
                    1, n_boxes
                )
                if concat_points is not None:
                    concat_points = (
                        torch.cat([box_coords, concat_points[0]], dim=1),
                        torch.cat([box_labels, concat_points[1]], dim=1),
                    )
                else:
                    concat_points = (box_coords, box_labels)

            mask_input = None
            if s in mask_dict:
                mask_input = torch.from_numpy(mask_dict[s]).to(self.device).float()
                if mask_input.ndim == 2:
                    mask_input = mask_input[None, None]
                mask_input = mask_input.clamp(-32.0, 32.0)
            sparse, dense = self.model.sam_prompt_encoder(
                points=concat_points, boxes=None, masks=mask_input
            )

            high_res = [fl[-1].unsqueeze(0) for fl in features["high_res_feats"]]
            low_res_masks, iou_pred, _, _ = self.model.sam_mask_decoder(
                image_embeddings=features["image_embed"][-1].unsqueeze(0),
                image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=multimask,
                repeat_image=False,
                high_res_features=high_res,
            )
            if multimask:
                best_idx = int(iou_pred[0].argmax())
                low_res_masks = low_res_masks[:, best_idx : best_idx + 1]

            slice_low_res[s] = low_res_masks.detach()
            masks = self._transforms.postprocess_masks(low_res_masks, orig_hw)
            seg[s] = (masks.squeeze().cpu().numpy() > 0).astype(np.uint8)

        logits = {k: v.squeeze().cpu().numpy() for k, v in slice_low_res.items()}
        # Quick local debug viewer: uncomment when needed.
        # self._debug_napari(prompt=prompt, seg=seg, logits=logits)
        return seg, logits

    def _debug_napari(self, prompt: Prompt, seg: np.ndarray, logits: dict[int, np.ndarray]) -> None:
        """Open a quick napari viewer with image, prompts, and prediction."""
        try:
            import napari  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "napari is required for debug visualization. Install with `pip install napari pyqt5`."
            ) from exc

        D, H, W = self._shape
        viewer = napari.Viewer(title="interbench.sam2 debug")
        viewer.add_image(
            self._img.astype(np.float32),
            name="image",
            colormap="gray",
            contrast_limits=(float(self._lo), float(self._hi)),
        )
        viewer.add_labels(seg.astype(np.uint8), name="seg")

        if prompt.has_points and prompt.point_labels is not None:
            pts = prompt.points.astype(float)
            lbs = prompt.point_labels.astype(int)
            fg, bg = pts[lbs == 1], pts[lbs == 0]
            if len(fg) > 0:
                viewer.add_points(fg, name="points_fg", ndim=3, size=8, face_color="lime")
            if len(bg) > 0:
                viewer.add_points(bg, name="points_bg", ndim=3, size=8, face_color="red")

        if prompt.has_boxes:
            pos_polys = []
            neg_polys = []
            box_labels = (
                np.asarray(prompt.box_labels, dtype=int)
                if prompt.box_labels is not None
                else np.ones(len(prompt.boxes), dtype=int)
            )
            for box, label in zip(np.asarray(prompt.boxes, dtype=float), box_labels):
                if box[0, 0] != box[0, 1]:
                    continue
                s = int(box[0, 0])
                jmin, jmax = box[1]
                kmin, kmax = box[2]
                poly = np.array(
                    [[s, jmin, kmin], [s, jmin, kmax], [s, jmax, kmax], [s, jmax, kmin]],
                    dtype=float,
                )
                if int(label) == 0:
                    neg_polys.append(poly)
                else:
                    pos_polys.append(poly)
            if pos_polys:
                viewer.add_shapes(
                    pos_polys,
                    shape_type="polygon",
                    name="boxes_positive",
                    edge_color="yellow",
                    face_color="transparent",
                    edge_width=2,
                )
            if neg_polys:
                viewer.add_shapes(
                    neg_polys,
                    shape_type="polygon",
                    name="boxes_negative",
                    edge_color="red",
                    face_color="transparent",
                    edge_width=2,
                )

        if logits:
            prob = np.zeros((D, H, W), dtype=np.float32)
            for s, lr in logits.items():
                lr_t = torch.as_tensor(lr, dtype=torch.float32)
                if lr_t.ndim < 4:
                    lr_t = lr_t.reshape(1, 1, *lr_t.shape[-2:])
                prob[s] = self._transforms.postprocess_masks(lr_t, (H, W)).squeeze().cpu().numpy()
            viewer.add_image(
                prob, name="pred_prob", colormap="magma", opacity=0.45, contrast_limits=(0.0, 1.0)
            )

        slices = prompt.slices_with_prompts()
        if len(slices) > 0:
            viewer.dims.set_point(0, int(slices[0]))
        napari.run()
