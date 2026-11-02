# Model wrappers

Each model is a thin wrapper (`<name>.py`) around the official release, registered under its
name in `registry.py` (default checkpoints in `CHECKPOINT_REGISTRY`, relative to
`INTERBENCH_MODELS`). Vendored upstream code lives in `utils/` and is treated as third party.
The wrappers follow the official inference code as closely as possible; where the benchmark
needs something upstream does not provide (e.g. multi-round refinement, 2D models on 3D
volumes), the choice is ours and listed below. Each module docstring has the line-level
upstream citations; this file summarises them.

## Shared conventions

- **Input space.** `set_image` receives the canonical volume from
  `io/loading.load_nifti_canonical`: RAS, array order `(Z, Y, X)` (axis 0 = through-plane),
  spacing `(sz, sy, sx)`, plus the dataset modality in `self.modality` (channel 0 of
  `dataset.json`, set by the runner; `base.is_ct` = name starts with "CT", so "microCT" and
  "3DUS" are not CT). Prompts arrive in the same space: points `(i, j, k)`, boxes `N x 3 x 2`
  with inclusive ends. Each wrapper converts to its own representation and maps the
  prediction back.
- **Runner contract.** `set_image` once per target (resets all state), then one `predict`
  per refinement step with the *accumulated* prompt; `predict` returns
  `(binary uint8 mask, logits or None)` and the runner passes the logits back as
  `prompt.mask` in the next step.
- **2D models on 3D data** (sam, sam2, medsam, sammed2d, scribbleprompt): every axial slice
  with a prompt is predicted independently (benchmark design; no upstream 3D protocol
  exists). Slices without a prompt are empty.
- **Timing.** The runner times `set_image` and each `predict` separately (CUDA-synchronised);
  the figures use `predict` time. What falls into `predict` differs by model (noted below).

## Overview

| Name | Dim | Prompts | Weights | Refinement |
|---|---|---|---|---|
| `sam` | 2D | points, boxes | `sam_vit_h_4b8939.pth` (ViT-H) | accumulated clicks per slice, low-res logits fed back |
| `sam2` | 2D | points, boxes | SAM 2.1 hiera-large (HF `facebook/sam2.1-hiera-large`) | accumulated clicks per slice, low-res logits fed back |
| `medsam` | 2D | boxes | `medsam_vit_b.pth` | none (box only) |
| `sammed2d` | 2D | points, boxes | `sam-med2d_b.pth` | accumulated clicks per slice, sigmoid probabilities fed back |
| `scribbleprompt` | 2D | points, boxes | ScribblePrompt-UNet (`ScribblePrompt_unet_v1_nf192_res128.pt`) | accumulated clicks per slice, logits fed back |
| `sam2video` | 3D | points, boxes | SAM 2.1 hiera-large video predictor | all clicks re-added to a fresh state every step |
| `medsam2` | 3D | points, boxes | `MedSAM2_latest.pt` (SAM 2.1 hiera-tiny, 512 px) | all clicks re-added to a fresh state every step |
| `sammed3d` | 3D | points | `sam_med3d_turbo.pth` | accumulated clicks + previous low-res logits |
| `segvol` | 3D | points, boxes | `SegVol_v1.pth` | re-run from scratch with accumulated prompts |
| `vista3d` | 3D | points | MONAI VISTA3D `model.pt` | all clicks + `prev_mask` |
| `nninteractive` | 3D | points, boxes, lasso, scribble, mask | `nnInteractive_v2.0` | incremental interactions in one session |
| `nninteractive_3dbbox` | 3D | as above, 3D boxes | `nnInteractive_v2.0_3DBBox` | as above |

## 2D models

### `sam` — Segment Anything
- Intensity: volume clipped to its 0.5/99.5 percentiles, scaled to uint8 RGB (no medical
  reference upstream; benchmark choice). SAM's `ResizeLongestSide` to 1024, pixel mean/std,
  bottom-right padding.
- Multimask: `multimask_output=True` + argmax predicted IoU only for a single click without a
  box; otherwise `False` and the single mask. Low-res logits of the returned mask are fed back
  as `mask_input`.
- Encoding is lazy and cached per slice, so slice encoding is timed inside `predict`.
- References: segment-anything `segment_anything/predictor.py` (`predict` docstring
  L115-120), `notebooks/predictor_example.ipynb`, SAM paper (Kirillov et al. 2023, App. A).

### `sam2` — Segment Anything 2 (image predictor)
- Weights: SAM 2.1 hiera-large, config `configs/sam2.1/sam2.1_hiera_l.yaml` (current official
  release, also used by `sam2video`), with the official dynamic-multimask-via-stability
  post-processing.
- Intensity as `sam`; resize to 1024, ImageNet normalisation (SAM2 transforms).
- Multimask: `True` + argmax only for a single click without a box, else `False`; logits fed
  back (clamped to ±32).
- References: facebookresearch/sam2 `sam2/sam2_image_predictor.py` (`predict`, L243,
  docstring L261-266), sam2 README (SAM 2.1 checkpoints).

### `medsam` — MedSAM (box only)
- Intensity as the official data preparation: CT window WL 40 / WW 400 = [-160, 240] HU;
  non-CT 0.5/99.5 percentiles of voxels > 0 of the whole volume with zero voxels kept at 0;
  uint8; per slice 3 channels, `skimage.transform.resize` to 1024 (order 3, anti-aliasing),
  min-max to [0, 1].
- One box per slice (the newest), `multimask_output=False`, sigmoid, bilinear upsampling,
  threshold 0.5.
- References: bowang-lab/MedSAM `pre_CT_MR.py` (L48-49, L97-118, L137-147),
  `MedSAM_Inference.py` (L44-70, L121-126).

### `sammed2d` — SAM-Med2D
- Intensity: plain per-slice min-max to [0, 255] ("Self-Min-Max" of SA-Med2D-20M), pixel
  mean/std, nearest resize to 256.
- Accumulated clicks; the previous prediction is fed back as **sigmoid probabilities** (this
  is what upstream does); `multimask_output=True` + argmax IoU.
- References: SA-Med2D-20M (Ye et al. 2023, arXiv:2311.11969); OpenGVLab/SAM-Med2D
  `DataLoader.py` L57-58, `utils.py` L166 and `generate_point` L198-201, `test.py` L99-103.

### `scribbleprompt` — ScribblePrompt-UNet
- Per-slice min-max to [0, 1], bilinear resize to 128; click/box coordinates scaled to 128 and
  truncated (as upstream `rescale_inputs`).
- The model returns logits (`return_logits=True`); they are fed back as `mask_input`;
  segmentation = sigmoid, bilinear upsampling, threshold 0.5.
- References: halleewong/ScribblePrompt `README.md` ("mask_input should be the logits"),
  `scribbleprompt/models/unet.py` (`predict`, `rescale_inputs`), demo `app.py`.

## 3D models

### `sam2video` — SAM 2.1 video predictor on slices as frames
- Weights: SAM 2.1 hiera-large (natural-image weights, no medical fine-tuning).
- Intensity: volume 0.5/99.5 percentiles to uint8 (benchmark choice), PIL resize to 1024,
  ImageNet normalisation (as SAM2 `load_video_frames`).
- Every `predict` builds a fresh inference state, adds all accumulated clicks/boxes per slice
  as conditioning frames, propagates forward, resets, propagates backward and ORs the two
  passes; logits > 0. This re-application of all clicks is a benchmark design: the official
  notebook adds corrections to the already tracked state instead, but our tracked-state
  implementation of that refined much worse on v3 (AUC 15.0 vs 29.0) and was dropped.
- The whole volume is re-propagated each step, so `predict` time includes frame encoding.
- Limitation: boxes are treated as axial (one 2D box per axial slice of the box's z-range);
  use axial single-slice boxes only (`box__static__3d_single_slice__axial`). A coronal or
  sagittal box degenerates to zero-height boxes.
- Reference: facebookresearch/sam2 (`sam2/sam2_video_predictor.py`,
  `notebooks/video_predictor_example.ipynb`).

### `medsam2` — MedSAM2
- Weights: `MedSAM2_latest.pt`, SAM 2.1 hiera-tiny at 512 px, with the official
  post-processing overrides.
- Intensity: CT window WL 40 / WW 400 (soft tissue; upstream scripts take dataset-specific
  windows); non-CT 0.5/99.5 percentiles of voxels > 0 with zero voxels reset to 0; uint8; RGB,
  Pillow default (bicubic) resize to 512, /255, ImageNet normalisation. Inference under
  `torch.autocast(bfloat16)`.
- Forward pass, reset, reverse pass, OR — as upstream; all accumulated clicks are re-added
  each step (MedSAM2 has no upstream multi-round refinement). Logits > 0; no
  largest-connected-component filter, no orientation flip.
- Notes: MedSAM2 was trained with a box as initial prompt (points only as corrections), so
  point-only prompting is outside its training setup. Boxes as for `sam2video` (axial only).
- References: bowang-lab/MedSAM2 (commit 332f30d) `medsam2_infer_3D_CT.py` (L220-224,
  L152, L256-283), `examples/infer_CT_LUNA25.py` (L80-102, L123, L172),
  `medsam2_infer_CT_lesion_npz_recist.py`; MedSAM2 paper (arXiv:2504.03600).

### `sammed3d` — SAM-Med3D
- Weights: `sam_med3d_turbo.pth` (the release the official README recommends).
- Axis order as upstream TorchIO `ToCanonical`: the canonical volume is transposed to
  (X, Y, Z) (spacing reversed), clicks mapped (z, y, x) -> (x, y, z), output transposed back.
- Resampled to 1.5 mm; a 128³ crop fixed at the first click, z-normalised on its foreground
  (> 0); no intensity clipping. Accumulated clicks + previous low-res logits as upstream;
  threshold `sigmoid > 0.5` (logits > 0).
- Benchmark choices / limitations: the upstream evaluation centres the crop on the GT box
  (GT leakage); we centre it on the first click and never re-crop, so later clicks outside
  the crop are dropped (fallback: one positive click at their mean).
- References: uni-medical/SAM-Med3D `utils/infer_utils.py` (L43-51, L145-161, L177-179,
  L257-270), `readme.md` (turbo checkpoint).

### `segvol` — SegVol
- Official zoom-out / zoom-in pipeline: ForegroundNorm, MinMax, CropForeground, resize to the
  zoom-out grid, sliding-window zoom-in (no spacing resampling, as upstream).
- Points and boxes are not combined (upstream asserts `not (use_box and use_point)`); only the
  last box is used. Negative clicks act in the zoom-out stage only; the zoom-in stage samples
  positive points from the user's positive clicks plus a box from the zoom-out prediction —
  all as upstream. `torch.manual_seed(42)` per predict for determinism.
- Checkpoint loaded with `strict=True` as upstream, after reconciling two library-version
  differences (transformers >= 5 `text_model.` prefix, MONAI >= 1.4 unused cross-attention
  modules); anything else falls back to `strict=False` with a warning.
- References: BAAI-DCAI/SegVol `inference_demo.py` (`main` L196), `utils/monai_inferers_utils.py`.

### `vista3d` — VISTA3D
- Runs the bundle's own MONAI pipeline (`configs/infer.yaml`: HU scaling -963.8..1053.7,
  `Orientationd(RAS)`, 1.5 mm `Spacingd`) on a temporary NIfTI written in RAS (X, Y, Z) order
  with the matching affine; clicks given as (x, y, z) floats, mapped with
  `inv(affine) @ original_affine`; output transposed back. Threshold 0.5.
- Point-only zero-shot prompting (`label_prompt=None`, `prompt_class=None` = supported-class
  embedding), `point_start = 0` (all clicks re-run each step), `prev_mask` = the prediction
  after the in-place largest-connected-component step. Float clicks that hit an upstream
  rounding IndexError are retried rounded (logged).
- Notes: the HU scaling is applied to every modality (VISTA3D is CT-only, as upstream). A
  CUDA OOM falls back to CPU output / CPU inference (upstream behaviour), which inflates time.
  The official zero-shot evaluation uses `prompt_class = 600`; we keep `None`.
- References: Project-MONAI/VISTA `vista3d/scripts/infer.py` (L174, L196-200, L221-225,
  L254-258), `scripts/debugger.py` (L59-62, L77-79, L93, L141), `configs/infer.yaml`.

### `nninteractive` / `nninteractive_3dbbox` — nnInteractive
- Our own method, run through the `nnInteractive` inference session
  (`use_torch_compile=True`, `torch_n_threads=8`); `set_image` resets the interactions and
  preprocesses in the background. The session does not use the spacing (voxel space).
- Interactions are added incrementally: points and boxes with `include_interaction` = label
  (positive includes, negative excludes); boxes get exclusive ends (+1); lasso and scribble
  prompts via `add_lasso_interaction` / `add_scribble_interaction` (nnInteractive only).
  `np.random.seed(0)` per target.
- `nninteractive_3dbbox` is the same wrapper with the 3D-box checkpoint (`nnInteractive_v2.0_3DBBox`),
  used for the static 3D-box runs (`box__static__3d__3d`).
- Note: `torch.compile` warm-up falls into the first target of a job, and the 8 torch threads
  differ from the other models (`OMP_NUM_THREADS=1` in the job environment).
