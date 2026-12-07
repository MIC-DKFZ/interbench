"""SAM-Med2D wrapper — 2D, slice-by-slice inference.

Intensity normalization: plain per-slice min-max to [0, 255] (uint8).  SAM-Med2D is
trained and evaluated on SA-Med2D-20M, whose 2D slices were exported with a per-image
min-max ("Self-Min-Max") normalization to [0, 255] (SA-Med2D-20M paper, Ye et al. 2023,
arXiv:2311.11969), and upstream reads these uint8 PNGs as they are (``DataLoader.py``
``TestingDataset.__getitem__`` L57-58: ``cv2.imread``, then
``(image - pixel_mean) / pixel_std``; ``utils.py`` ``train_transforms`` L153-160: nearest
resize to 256x256, or zero padding to 256x256 when both sides are smaller. This wrapper always
resizes, also slices smaller than 256 px).

Prompting and decoding follow upstream: accumulated clicks, sigmoid probabilities of the
previous prediction fed back as ``mask_input`` (``utils.py`` ``generate_point``
L184-197 / ``test.py``), ``multimask_output=True`` + argmax predicted IoU (``test.py``
``--multimask`` default True, L99-103).
"""

from __future__ import annotations

from argparse import Namespace

import numpy as np
import torch
import torch.nn.functional as F

from interbench.models.base import InteractiveModel
from interbench.models.prompt_checks import check_prompt
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt


@register_model
class SAMMed2DModel(InteractiveModel):
    name = "sammed2d"
    dim = 2
    supported_prompt_types = {"points", "boxes"}
    _image_size = 256

    def _load_model(self) -> None:
        from interbench.models.upstream import load, torch_load_full

        (segment_anything,) = load("sammed2d", "segment_anything")  # SAM-Med2D's segment_anything (with adapters)
        args = Namespace()
        args.image_size = self._image_size
        args.encoder_adapter = True
        args.sam_checkpoint = str(self.checkpoint_path)
        with torch_load_full():  # the released checkpoint holds more than tensors
            self.model = segment_anything.sam_model_registry["vit_b"](args).to(self.device).eval()
        self._pixel_mean = self.model.pixel_mean.squeeze().cpu().numpy()
        self._pixel_std = self.model.pixel_std.squeeze().cpu().numpy()

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._img = image
        self._shape = image.shape
        self._embeddings: dict[int, torch.Tensor] = {}

    def _scale_coords(self, jk: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
        oh, ow = orig_hw
        nh, nw = self._image_size, self._image_size
        c = jk.copy().astype(float)
        c[..., 0] *= nh / oh
        c[..., 1] *= nw / ow
        return c

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, dict]:
        check_prompt(self, prompt, multi_slice_boxes=False)
        D, H, W = self._shape
        new_size = (self._image_size, self._image_size)
        orig_hw = (H, W)
        seg = np.zeros((D, H, W), dtype=np.uint8)
        slices = prompt.slices_with_prompts()
        mask_dict = prompt.mask if isinstance(prompt.mask, dict) else {}
        slice_low_res: dict[int, torch.Tensor] = {}

        for s in slices:
            # ---- preprocess slice ----
            if s not in self._embeddings:
                sl = self._img[s].astype(np.float64)
                # Self-Min-Max to [0, 255]
                sl = np.round((sl - sl.min()) / (sl.max() - sl.min() + 1e-6) * 255).astype(np.uint8)
                sl_rgb = np.repeat(sl[..., None], 3, axis=-1).astype(float)
                sl_rgb = (sl_rgb - self._pixel_mean) / self._pixel_std
                # Resize to 256×256
                sl_t = torch.from_numpy(sl_rgb).permute(2, 0, 1).float()
                sl_t = F.interpolate(sl_t[None], size=new_size, mode="nearest")[0]
                sl_t = sl_t[None].to(self.device)
                emb = self.model.image_encoder(sl_t)
                self._embeddings[s] = emb.cpu()

            emb = self._embeddings[s].to(self.device)

            # ---- per-slice prompts ----
            pt_arg = None
            box_arg = None

            if prompt.has_points:
                mask = prompt.points[:, 0].astype(int) == s
                if mask.any():
                    jk = prompt.points[mask][:, 1:3]  # (N, 2): j, k
                    jk_scaled = self._scale_coords(jk, orig_hw)
                    # Model expects (x, y) = (k, j)
                    xy = jk_scaled[:, ::-1].copy()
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
                    # Preserve the old one-box-per-slice behavior by using the
                    # newest box on this slice.
                    box = np.asarray(slice_boxes[-1], dtype=float)
                    jmin, jmax = box[1]
                    kmin, kmax = box[2]
                    corners = np.array([[jmin, kmin], [jmax, kmax]], dtype=float)
                    corners_scaled = self._scale_coords(corners, orig_hw)
                    # (x1, y1, x2, y2) = (kmin_s, jmin_s, kmax_s, jmax_s)
                    box_arr = np.array(
                        [
                            corners_scaled[0, 1],
                            corners_scaled[0, 0],
                            corners_scaled[1, 1],
                            corners_scaled[1, 0],
                        ]
                    )
                    box_t = torch.as_tensor(box_arr, dtype=torch.float, device=self.device)[
                        None, None
                    ]
                    box_arg = box_t

            if pt_arg is None and box_arg is None:
                continue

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
                multimask_output=True,
            )
            best_idx = iou_pred[0].argmax()
            best_mask = low_res[:, best_idx : best_idx + 1]
            slice_low_res[s] = best_mask.detach()

            # Upsample in two steps to match original code
            mask_256 = F.interpolate(best_mask, new_size, mode="bilinear", align_corners=False)
            mask_orig = F.interpolate(mask_256, orig_hw, mode="bilinear", align_corners=False)
            mask_orig = torch.sigmoid(mask_orig)
            seg[s] = (mask_orig.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        logits = {k: torch.sigmoid(v).squeeze().cpu().numpy() for k, v in slice_low_res.items()}
        return seg, logits
