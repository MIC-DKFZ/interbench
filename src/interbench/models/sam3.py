"""SAM 3 wrapper — 2D, slice-by-slice inference with visual prompts.

SAM 3 (``facebook/sam3``) has two heads on one vision encoder: the concept detector
(text / exemplar prompts) and the *tracker*, which is the SAM 2 style promptable
segmenter (points, boxes, mask input).  The benchmark prompts are points and boxes,
so this wrapper uses the tracker only, through ``transformers.Sam3TrackerModel``
(loads the tracker weights from the SAM 3 checkpoint, the detector is dropped).

Weights: the directory ``$INTERBENCH_MODELS/sam3`` if it exists (a snapshot of the
Hugging Face repository), otherwise ``facebook/sam3`` from the Hugging Face hub.  The
repository is gated: access has to be requested and ``hf auth login`` run once.

Preprocessing, multimask policy and mask feedback follow the ``sam2`` wrapper:
percentile clip (0.5 / 99.5) to uint8, resize to the model resolution (1008), and

* an ambiguous prompt (a single click without a box on the slice) is decoded with
  ``multimask_output=True`` and the mask with the highest predicted IoU is taken;
* every other prompt with ``multimask_output=False`` (dynamic multimask via
  stability is on in the released configuration);
* the low-res logits of the returned mask are the ``mask_input`` of the next step.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from interbench.models.base import InteractiveModel
from interbench.models.prompt_checks import check_prompt
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

HF_REPO = "facebook/sam3"
# ``Sam3ImageProcessor``: mean = std = 0.5 per channel (IMAGENET_STANDARD_MEAN / _STD).
_MEAN, _STD = 0.5, 0.5
# Prompt-encoder labels of the two corners of a box.
_BOX_CORNER_LABELS = (2, 3)


def sam3_source(checkpoint_path: Path | None) -> str:
    """Local snapshot directory if present, else the Hugging Face repository id."""
    if checkpoint_path is not None and Path(checkpoint_path).is_dir():
        return str(checkpoint_path)
    return HF_REPO


def to_uint8(image: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Percentile-clipped volume / slice as uint8 in [0, 255]."""
    return np.round((np.clip(image, lo, hi) - lo) / (hi - lo + 1e-10) * 255.0).astype(np.uint8)


def preprocess_slice(slice_u8: np.ndarray, size: int) -> torch.Tensor:
    """(H, W) uint8 -> (3, size, size) float tensor, normalised for SAM 3."""
    pil = Image.fromarray(slice_u8).convert("RGB").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    return (x - _MEAN) / _STD


def slice_prompts(
    prompt: Prompt, s: int
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
    """Prompts on slice *s* in (x, y) = (k, j) pixel coordinates.

    Returns ``(points, labels, boxes, n_ambiguous)``: clicks (a negative box counts as
    a negative click at its centre), their labels, positive boxes as ``[x0, y0, x1, y1]``
    and ``n_ambiguous`` = 1 if the slice carries exactly one click and no box.
    """
    points = labels = boxes = None
    n_clicks = n_boxes = 0
    if prompt.has_points:
        on_slice = prompt.points[:, 0].astype(int) == s
        if on_slice.any():
            points = prompt.points[on_slice][:, 1:3].astype(float)[:, ::-1].copy()
            labels = prompt.point_labels[on_slice].astype(int)
            n_clicks = int(on_slice.sum())
    if prompt.has_boxes:
        box_labels = (
            np.asarray(prompt.box_labels, dtype=int)
            if prompt.box_labels is not None
            else np.ones(len(prompt.boxes), dtype=int)
        )
        positive, negative = [], []
        for box, label in zip(np.asarray(prompt.boxes), box_labels):
            if box[0, 0] != box[0, 1] or int(box[0, 0]) != s:
                continue
            jmin, jmax = box[1].astype(float)
            kmin, kmax = box[2].astype(float)
            if int(label) == 0:
                negative.append([(kmin + kmax) / 2.0, (jmin + jmax) / 2.0])
            else:
                positive.append([kmin, jmin, kmax, jmax])
        n_boxes = len(positive) + len(negative)
        if positive:
            boxes = np.asarray(positive, dtype=float)
        if negative:
            neg = np.asarray(negative, dtype=float)
            neg_labels = np.zeros(len(negative), dtype=int)
            points = neg if points is None else np.concatenate([points, neg])
            labels = neg_labels if labels is None else np.concatenate([labels, neg_labels])
    return points, labels, boxes, int(n_clicks == 1 and n_boxes == 0)


def encode_prompts(
    points: np.ndarray | None,
    labels: np.ndarray | None,
    boxes: np.ndarray | None,
    orig_hw: tuple[int, int],
    size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse prompts as one point sequence in model coordinates.

    Box corners (labels 2 / 3) come first, then the clicks — the order of the
    official predictors.  Shapes ``(1, 1, N, 2)`` and ``(1, 1, N)``.
    """
    coords, labs = [], []
    if boxes is not None:
        coords.append(np.asarray(boxes, dtype=float).reshape(-1, 2))
        labs.append(np.tile(_BOX_CORNER_LABELS, len(boxes)))
    if points is not None:
        coords.append(np.asarray(points, dtype=float))
        labs.append(np.asarray(labels, dtype=int))
    xy = torch.as_tensor(np.concatenate(coords), dtype=torch.float32, device=device)
    h, w = orig_hw
    xy = xy * torch.tensor([size / w, size / h], dtype=torch.float32, device=device)
    lab = torch.as_tensor(np.concatenate(labs), dtype=torch.int32, device=device)
    return xy[None, None], lab[None, None]


@register_model
class SAM3Model(InteractiveModel):
    """SAM 3 tracker head, prompted on every slice."""

    name = "sam3"
    dim = 2
    supported_prompt_types = {"points", "boxes"}

    def _load_model(self) -> None:
        from transformers import Sam3TrackerModel

        self.model = (
            Sam3TrackerModel.from_pretrained(sam3_source(self.checkpoint_path))
            .to(self.device)
            .eval()
        )
        self._size = int(self.model.prompt_encoder.input_image_size)

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._shape = image.shape
        self._orig_hw = (image.shape[1], image.shape[2])
        self._lo, self._hi = np.percentile(image, 0.5), np.percentile(image, 99.5)
        self._img = image
        self._embeddings: dict[int, list[torch.Tensor]] = {}

    def _slice_embeddings(self, s: int) -> list[torch.Tensor]:
        if s not in self._embeddings:
            x = preprocess_slice(to_uint8(self._img[s], self._lo, self._hi), self._size)
            feats = self.model.get_image_embeddings(x[None].to(self.device))
            self._embeddings[s] = [f.cpu() for f in feats]
        return [f.to(self.device) for f in self._embeddings[s]]

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, dict]:
        check_prompt(self, prompt, negative_boxes=True, multi_slice_boxes=False)
        seg = np.zeros(self._shape, dtype=np.uint8)
        mask_dict = prompt.mask if isinstance(prompt.mask, dict) else {}
        logits: dict[int, np.ndarray] = {}

        for s in prompt.slices_with_prompts():
            points, labels, boxes, ambiguous = slice_prompts(prompt, s)
            if points is None and boxes is None:
                continue
            input_points, input_labels = encode_prompts(
                points, labels, boxes, self._orig_hw, self._size, self.device
            )
            input_masks = None
            if s in mask_dict:
                input_masks = torch.from_numpy(mask_dict[s]).to(self.device).float()
                input_masks = input_masks.reshape(1, 1, *input_masks.shape[-2:]).clamp(-32.0, 32.0)

            multimask = bool(ambiguous)
            out = self.model(
                image_embeddings=self._slice_embeddings(s),
                input_points=input_points,
                input_labels=input_labels,
                input_masks=input_masks,
                multimask_output=multimask,
            )
            low_res = out.pred_masks[0, 0]  # (n_masks, h, w)
            best = int(out.iou_scores[0, 0].argmax()) if multimask else 0
            low_res = low_res[best : best + 1][None]  # (1, 1, h, w)

            logits[s] = low_res.squeeze().float().cpu().numpy()
            mask = F.interpolate(low_res.float(), self._orig_hw, mode="bilinear", align_corners=False)
            seg[s] = (mask.squeeze().cpu().numpy() > 0).astype(np.uint8)

        return seg, logits
