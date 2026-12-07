# Model wrappers

Each model is a thin wrapper (`<name>.py`) around the official release, registered under its
name in `registry.py` (default checkpoints in `CHECKPOINT_REGISTRY`, relative to
`INTERBENCH_MODELS`). Methods that are not installable packages use the code of their official repository at a
pinned commit, fetched with `interbench fetch-upstream` (`upstream.py` lists repositories, commits and licenses).
Apart from the few adapted pieces listed in [THIRD_PARTY.md](../../../THIRD_PARTY.md), nothing of it is copied into
this repository.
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
- **2D models on 3D data** (sam, sam2, sam3, medsam, sammed2d, scribbleprompt): every axial slice
  with a prompt is predicted independently (benchmark design, no upstream 3D protocol
  exists). Slices without a prompt are empty. At every step, every prompted slice is decoded again with its clicks and
  its own previous logits as `mask_input`, also slices that got no new click. For a slice with a single click and no
  box, `sam`, `sam2` and `sam3` keep `multimask_output=True` (the mask with the highest predicted IoU) also when
  `mask_input` is given, where SAM's example notebook uses `False`.
- **Prompt checks.** A wrapper raises an error for a prompt type it does not support, for a negative box, and (2D
  wrappers) for a box over several slices, instead of ignoring it. Exception: `sam2` and `sam3` turn a negative box into
  a negative click at the box centre, a benchmark choice without an upstream counterpart. The runner only schedules
  strategies whose prompt types a model fully supports.
- **Devices.** Every model runs on one GPU. SegVol and the VISTA3D bundle use `cuda:0`.
- **Timing.** The runner times `set_image` and each `predict` separately (CUDA-synchronised);
  the figures use `predict` time. What falls into `predict` differs by model (noted below).
  Every `set_image` gets its own C-contiguous copy of the volume, made before the timed call.
  Once per job and model it also records the startup: the model construction (loading the weights and the
  library's own warm-up, e.g. torch.compile; Python imports excluded), in
  `$INTERBENCH_RESULTS/startup_times/<model>/<host>_<pid>_<time>.json` with host, GPU and scheduler job id. After that
  the runner calls `model.warmup()` (benchmark only, recorded separately, not part of the startup), which keeps
  one-off costs out of the first target's timed calls (µSAM2; a no-op for the other models, nnInteractive warms up
  itself at load). After
  every target it calls `model.release()`, also untimed, which frees per-target state (µSAM2: the volume's
  embeddings; a no-op for the other models).

### What is timed

`predict` times are what the paper reports as inference time; `set_image` runs once per target (it resets all state)
and is recorded separately. Where each model's encoding falls:

| Model | `set_image` (recorded separately) | `predict` (timed per step) |
|---|---|---|
| `sam`, `sam2`, `sam3` | intensity preparation | encoding of every prompted slice not yet encoded (cached per target), decoding |
| `sammed2d` | stores the volume | encoding of every prompted slice not yet encoded (cached per target), decoding |
| `medsam` | intensity preparation | encoding and decoding of every prompted slice |
| `scribbleprompt` | stores the volume | the full UNet on every prompted slice (no separate encoder) |
| `sam2video`, `medsam2`, `sam3video` | intensity preparation and resizing of all slices | a fresh state, encoding of every slice, all prompts re-added, both propagation passes |
| `sammed3d` | resampling to 1.5 mm | first step: the 128³ crop around the first click and its encoding; then decoding |
| `segvol` | intensity preparation and the zoom-out resize | zoom-out encoding of the volume and the zoom-in windows, every step |
| `vista3d` | the bundle's preprocessing (temporary NIfTI, resampling) | one window per accumulated click, every step |
| `usam2_t`, `usam2_l`, `usam2_s_*` | encoding of the volume (in 512 px in-plane tiles when slices are larger than 768 px) and `init_state` or the tiled segmenter (as upstream's per-image initialization) | adding the prompts, full propagation |
| `nninteractive*` | the session's preprocessing (no separate encoder) | the network on the interaction's region, every step |

So µSAM2's image encoder runs in `set_image` and is not part of its reported inference time, while every other method
encodes inside `predict`. A step with nothing left to correct (Dice 1 or no error region) records a predict time of 0.

## Overview

| Name | Dim | Prompts | Weights | Refinement |
|---|---|---|---|---|
| `sam` | 2D | points, boxes | `sam_vit_h_4b8939.pth` (ViT-H) | accumulated clicks per slice, low-res logits fed back |
| `sam2` | 2D | points, boxes | SAM 2.1 hiera-large (HF `facebook/sam2.1-hiera-large`) | accumulated clicks per slice, low-res logits fed back |
| `sam3` | 2D | points, boxes | SAM 3 tracker head (HF `facebook/sam3`, gated) | accumulated clicks per slice, low-res logits fed back |
| `medsam` | 2D | boxes | `medsam_vit_b.pth` | none (box only) |
| `sammed2d` | 2D | points, boxes | `sam-med2d_b.pth` | accumulated clicks per slice, sigmoid probabilities fed back |
| `scribbleprompt` | 2D | points, boxes | ScribblePrompt-UNet (`ScribblePrompt_unet_v1_nf192_res128.pt`) | accumulated clicks per slice, logits fed back |
| `sam2video` | 3D | points, boxes | SAM 2.1 hiera-large video predictor | all clicks re-added to a fresh state every step |
| `sam3video` | 3D | points, boxes | SAM 3 tracker head, video propagation | all clicks re-added to a fresh session every step |
| `usam2_t` / `usam2_l` | 3D | points, boxes | µSAM2 `hvit_t_cells` / `hvit_l_cells` (SAM 2.1 hiera-tiny / -large, microscopy fine-tune) | every click added to one tracked state, re-propagated every step |
| `usam2_s_em_mito` / `usam2_s_em_nuclei` | 3D | points, boxes | µSAM2 organelle models `hvit_s_em_mito` / `hvit_s_em_nuclei` | as `usam2_t` |
| `medsam2` | 3D | points, boxes | `MedSAM2_latest.pt` (SAM 2.1 hiera-tiny, 512 px) | all clicks re-added to a fresh state every step |
| `sammed3d` | 3D | points | `sam_med3d_turbo.pth` | accumulated clicks + previous low-res logits |
| `segvol` | 3D | points, boxes | `SegVol_v1.pth` | re-run from scratch with accumulated prompts |
| `vista3d` | 3D | points | MONAI VISTA3D `model.pt` | all clicks + `prev_mask` |
| `nninteractive` | 3D | points, boxes, lasso, scribble | `nnInteractive_v2.0` | incremental interactions in one session |
| `nninteractive_v1` | 3D | as `nninteractive` | `nnInteractive_v1.0` (the pre-release model) | as `nninteractive` |
| `nninteractive_3dbbox` | 3D | 3D boxes | `nnInteractive_v2.0_3DBBox` | as `nninteractive` |

## Weights

Weights are not part of interbench. Put them below `$INTERBENCH_MODELS` as listed here (the names are in
`CHECKPOINT_REGISTRY` in `registry.py`). A missing file raises an error, except for the weights that the method's
library downloads from the Hugging Face hub itself. The terms are those stated by each source at the time of writing.
Check them at the source before using the weights.

| Model | Below `$INTERBENCH_MODELS` | Source | Terms stated by the source |
|---|---|---|---|
| `sam` | `sam_vit_h_4b8939.pth` | [segment-anything](https://github.com/facebookresearch/segment-anything#model-checkpoints) | Apache-2.0 |
| `sam2`, `sam2video` | nothing (downloaded to the Hugging Face cache) | [facebook/sam2.1-hiera-large](https://huggingface.co/facebook/sam2.1-hiera-large) | Apache-2.0 |
| `sam3`, `sam3video` | `sam3/` (a snapshot of the repository), or the Hugging Face cache | [facebook/sam3](https://huggingface.co/facebook/sam3) (gated: request access, then log in) | SAM License |
| `medsam` | `medsam_vit_b.pth` | [MedSAM](https://github.com/bowang-lab/MedSAM) (link in its README) | not stated for the weights (code: Apache-2.0) |
| `medsam2` | `MedSAM2_latest.pt` | [wanglab/MedSAM2](https://huggingface.co/wanglab/MedSAM2) | research and education only (model card) |
| `sammed2d` | `sam-med2d_b.pth` | [SAM-Med2D](https://github.com/OpenGVLab/SAM-Med2D) (link in its README) | not stated for the weights (code: Apache-2.0) |
| `sammed3d` | `sam_med3d_turbo.pth` | [blueyo0/SAM-Med3D](https://huggingface.co/blueyo0/SAM-Med3D) | Apache-2.0 (model card) |
| `segvol` | `SegVol_v1.pth` | [SegVol](https://github.com/BAAI-DCAI/SegVol) (Google Drive link in its README) | not stated for the weights (code: MIT) |
| `vista3d` | `model.pt` | [nvidia/NV-Segment-CT](https://huggingface.co/nvidia/NV-Segment-CT), file `vista3d_pretrained_model/model_monai1.3.pt` saved as `model.pt` | NVIDIA Open Model License (earlier releases: NVIDIA OneWay Noncommercial License) |
| `scribbleprompt` | `ScribblePrompt_unet_v1_nf192_res128.pt` | [ScribblePrompt](https://github.com/halleewong/ScribblePrompt) (link in its README) | not stated for the weights (code: Apache-2.0) |
| `usam2_t`, `usam2_l`, `usam2_s_em_mito`, `usam2_s_em_nuclei` | `usam2/hvit_t_cells.pt`, `usam2/hvit_l_cells.pt`, `usam2/hvit_s_em_mito.pt`, `usam2/hvit_s_em_nuclei.pt` | micro_sam 2.0.1, which downloads them into its cache (for example with `micro_sam info --download hvit_t_cells`). Copy them from there. | not stated for the weights (code: MIT) |
| `nninteractive_v1` | `nnInteractive_v1.0/` | [MIC-DKFZ/nnInteractive](https://huggingface.co/MIC-DKFZ/nnInteractive) | CC BY-NC-SA 4.0 |
| `nninteractive` | `nnInteractive_v2.0/` | [MIC-DKFZ/nnInteractive](https://huggingface.co/MIC-DKFZ/nnInteractive) | CC BY-NC-SA 4.0 |
| `nninteractive_3dbbox` | `nnInteractive_v2.0_3DBBox/` | not published | |

## Strategies used in the paper

Strategy names (see [`../strategies/README.md`](../strategies/README.md)) read
`{type}__{static|interactive}__{scope}__{initial slice/point}__{error}_error__{n}steps`:

- **Initial prompt.** `3d`: click at the EDT centre of the 3D object. `axial`: click at the 2D
  EDT centre on the axial slice with the most foreground. `all_axes`: as `axial`, but the
  slice with the most foreground over all three axes.
- **Correction (each of the 10 steps).** `3d_error`: click at the EDT centre of the largest 3D
  error component. `axial_error` / `all_axes_error`: click at the 2D EDT centre of the largest
  2D error component over the axial slices / the slices of all three axes. A false negative
  gives a positive click, a false positive a negative one; `_fn_error` corrects false
  negatives only (positive clicks only).
- **2D slice-wise** (`2d_slice_wise__axial__axial_error`): one click on every axial slice that
  contains the object, then in each step one click on every axial slice that still has an
  error (largest 2D error component of that slice), so a 2D step costs about one click per
  slice.
- **Boxes.** `box__static__2d_per_slice__3d__interpolation_1parts`: the 3D bounding box of the
  object, given as the same 2D box on every axial slice of its z-range.
  `box__static__3d_single_slice__axial`: the 2D bounding box on the axial slice with the most
  foreground. `box__static__3d__3d`: the 3D bounding box.

The paper runs one point scheme for all volumetric methods (axial initial click, axial corrections) and the slice-wise
axial scheme for all 2D methods. SegVol gets positive corrections only, because its zoom-in stage only uses positive
points (upstream). The other three 3D sampling schemes are compared in Supplementary Fig. 5. Every run is listed in
`paper/nninteractive/recipes.yaml`.

| Model | Point strategy | Box strategy |
|---|---|---|
| `sam`, `sam2`, `sam3`, `sammed2d`, `scribbleprompt` | `point__interactive__2d_slice_wise__axial__axial_error__10steps` | `box__static__2d_per_slice__3d__interpolation_1parts` |
| `medsam` | – (box only) | `box__static__2d_per_slice__3d__interpolation_1parts` |
| `sam2video`, `medsam2`, `usam2_t`, `usam2_l`, `nninteractive` | `point__interactive__3d__axial__axial_error__10steps` | `box__static__3d_single_slice__axial` |
| `sammed3d`, `vista3d` | `point__interactive__3d__axial__axial_error__10steps` | – (points only) |
| `segvol` | `point__interactive__3d__axial__axial_fn_error__10steps` | `box__static__3d__3d` |
| `nninteractive_3dbbox` | – | `box__static__3d__3d` |

The comparison with µSAM2 on its own test sets (Supplementary Note 4) runs `nninteractive`, `nninteractive_v1`,
`usam2_t`, `usam2_l` and the organelle models (`usam2_s_em_mito` on mitochondria, `usam2_s_em_nuclei` on nuclei in
electron microscopy) with `point__interactive__3d__axial__axial_error__10steps` and
`box_point__interactive__3d_single_slice__axial__axial_error__10steps`. The µSAM2 models also ran
`point_pair__interactive__3d__axial__axial_error__5steps`, an additional run reported in Supplementary Note 4.

## 2D models

### `sam`: Segment Anything
- **Strategies:** points `2d_slice_wise__axial__axial_error`; boxes `interpolation_1parts` (one 2D box per axial slice).
- Intensity: volume clipped to its 0.5/99.5 percentiles, scaled to uint8 RGB (no medical
  reference upstream; benchmark choice). SAM's `ResizeLongestSide` to 1024, pixel mean/std,
  bottom-right padding.
- Multimask: `multimask_output=True` + argmax predicted IoU only for a single click without a
  box; otherwise `False` and the single mask. Low-res logits of the returned mask are fed back
  as `mask_input`.
- Encoding is lazy and cached per slice, so slice encoding is timed inside `predict`.
- References: segment-anything `segment_anything/predictor.py` (`predict` docstring
  L115-120), `notebooks/predictor_example.ipynb`, SAM paper (Kirillov et al. 2023, App. A).

### `sam2`: Segment Anything 2 (image predictor)
- **Strategies:** points `2d_slice_wise__axial__axial_error`; boxes `interpolation_1parts`.
- Weights: SAM 2.1 hiera-large, config `configs/sam2.1/sam2.1_hiera_l.yaml` (current official
  release, also used by `sam2video`), with the official dynamic-multimask-via-stability
  post-processing.
- Intensity as `sam`; resize to 1024, ImageNet normalisation (SAM2 transforms).
- Multimask: `True` + argmax only for a single click without a box, else `False`. Logits fed
  back (clamped to ±32).
- Runs in fp32 (SAM 2's examples use `torch.autocast` with bfloat16).
- References: facebookresearch/sam2 `sam2/sam2_image_predictor.py` (`predict`, L243,
  docstring L261-266), sam2 README (SAM 2.1 checkpoints).

### `sam3`: Segment Anything 3 (tracker head, image)
- **Strategies:** as `sam2` (points `2d_slice_wise__axial__axial_error`, boxes `interpolation_1parts`).
- SAM 3 has a concept detector (text / exemplar prompts) and a tracker, the SAM 2 style
  promptable segmenter. The benchmark prompts are points and boxes, so only the tracker is
  used: `transformers.Sam3TrackerModel` (needs `transformers>=5.8`), which loads the tracker
  weights of the SAM 3 checkpoint. No text prompt is given.
- Weights: the directory `$INTERBENCH_MODELS/sam3` if it exists (snapshot of the Hugging Face
  repository `facebook/sam3`), else the Hugging Face hub. The repository is gated: request
  access, then `hf auth login`, or `hf download facebook/sam3 --local-dir $INTERBENCH_MODELS/sam3`.
- Intensity as `sam`; PIL resize to 1008, mean = std = 0.5 (`Sam3ImageProcessor` defaults).
- Multimask and logits feedback as `sam2`. Encoding is lazy and cached per slice.
- Reference: transformers `models/sam3_tracker/modeling_sam3_tracker.py`; facebookresearch/sam3.

### `medsam`: MedSAM (box only)
- **Strategies:** boxes `interpolation_1parts` (no points).
- Intensity as the official data preparation: CT window WL 40 / WW 400 = [-160, 240] HU;
  non-CT 0.5/99.5 percentiles of voxels > 0 of the whole volume with zero voxels kept at 0;
  uint8; per slice 3 channels, `skimage.transform.resize` to 1024 (order 3, anti-aliasing),
  min-max to [0, 1].
- One box per slice (the newest), `multimask_output=False`, sigmoid, bilinear upsampling,
  threshold 0.5.
- References: bowang-lab/MedSAM `pre_CT_MR.py` (L48-49, L97-118, L137-147),
  `MedSAM_Inference.py` (L44-70, L121-126).

### `sammed2d`: SAM-Med2D
- **Strategies:** points `2d_slice_wise__axial__axial_error`; boxes `interpolation_1parts`.
- Intensity: plain per-slice min-max to [0, 255] ("Self-Min-Max" of SA-Med2D-20M), pixel
  mean/std, nearest resize to 256 (upstream pads slices that are smaller than 256 in both dimensions instead).
- Accumulated clicks; the previous prediction is fed back as **sigmoid probabilities** (this
  is what upstream does); `multimask_output=True` + argmax IoU.
- References: SA-Med2D-20M (Ye et al. 2023, arXiv:2311.11969); OpenGVLab/SAM-Med2D
  `DataLoader.py` L57-58, `utils.py` (`train_transforms` L153-160, `generate_point` L184-197), `test.py` L99-103.

### `scribbleprompt`: ScribblePrompt-UNet
- **Strategies:** points `2d_slice_wise__axial__axial_error`; boxes `interpolation_1parts`.
- Per-slice min-max to [0, 1], bilinear resize to 128; click/box coordinates scaled to 128 and
  truncated (as upstream `rescale_inputs`).
- The model returns logits (`return_logits=True`); they are fed back as `mask_input`;
  segmentation = sigmoid, bilinear upsampling, threshold 0.5.
- References: halleewong/ScribblePrompt `README.md` ("mask_input should be the logits"),
  `scribbleprompt/models/unet.py` (`predict`, `rescale_inputs`), demo `app.py`.

## 3D models

### `sam2video`: SAM 2.1 video predictor on slices as frames
- **Strategies:** points `3d__axial__axial_error`; boxes `3d_single_slice__axial`.
- Weights: SAM 2.1 hiera-large (natural-image weights, no medical fine-tuning).
- Intensity: volume 0.5/99.5 percentiles to uint8 (benchmark choice), PIL bilinear resize to 1024 (SAM 2's
  `load_video_frames` uses Pillow's default, bicubic), ImageNet normalisation. Runs in fp32 (SAM 2's examples use
  bfloat16).
- The SAM 2 package installed from its repository has no compiled `_C` extension, so the post-processing's hole
  filling (`fill_hole_area=8`) is skipped, here and in `medsam2`.
- Every `predict` builds a fresh inference state, adds all accumulated clicks/boxes per slice
  as conditioning frames, propagates forward, resets, propagates backward and ORs the two
  passes, logits > 0. This re-application of all clicks is a benchmark design. The official
  notebook adds corrections to the already tracked state instead. Re-applying all clicks gave
  SAM2 video better refinement than that, so the benchmark uses the option more favourable to it.
- The whole volume is re-propagated each step, so `predict` time includes frame encoding.
- Limitation: boxes are treated as axial (one 2D box per axial slice of the box's z-range);
  use axial single-slice boxes only (`box__static__3d_single_slice__axial`). A coronal or
  sagittal box degenerates to zero-height boxes.
- Reference: facebookresearch/sam2 (`sam2/sam2_video_predictor.py`,
  `notebooks/video_predictor_example.ipynb`).

### `sam3video`: SAM 3 tracker on slices as frames
- Not used in the paper: a prediction took several times as long as `sam2video`'s. Not covered by the GPU
  regression tests.
- `transformers.Sam3TrackerVideoModel`, weights and preprocessing as `sam3`.
- Inference scheme of `sam2video`: every `predict` builds fresh sessions with all accumulated
  clicks / boxes as conditioning frames, one propagated forward and one backward from the
  first prompted slice, masks OR-ed; logits > 0. Box limitation as `sam2video` (axial only).
- Frames stay on the CPU for volumes with 600 or more slices.
- Reference: transformers `models/sam3_tracker_video/modeling_sam3_tracker_video.py`.

### `usam2_t` / `usam2_l`: µSAM2 (Segment Anything for Microscopy 2) on slices as frames
- **Strategies:** the axial schemes, closest to µSAM2's own 3D evaluation (initial prompt on one axial slice, each
  correction on the axial slice with the error): `point__interactive__3d__axial__axial_error` and
  `box_point__interactive__3d_single_slice__axial__axial_error` (10 steps, as everywhere). µSAM2's own evaluation
  differs: first prompt on the middle slice of the object, then a random positive + negative click per step on the slice
  with the most wrong pixels, 7 steps. `point_pair__interactive__3d__axial__axial_error__5steps` is the pairing on our
  axial scheme: a positive and a negative click per step on the slice the single-click scheme corrects, 5 steps = the
  same 10 correction clicks.
- Weights: two of the four microscopy generalists. `usam2_t` = `hvit_t_cells`, the authors' default (fastest; their
  interactive evaluation runs the tiny backbone). `usam2_l` = `hvit_l_cells`, the largest, with which the µSAM2
  preprint reports its main results. `$INTERBENCH_MODELS/usam2/<model>.pt` (micro_sam's registered files); a missing file raises instead of
  downloading.
- EM organelle specialists: `usam2_s_em_mito` = `hvit_s_em_mito` and `usam2_s_em_nuclei` = `hvit_s_em_nuclei`, the
  models µSAM2's preprint uses for EM mitochondria and EM nuclei (Fig. 6, "µSAM2*"). The generalists are not trained on
  these structures (the authors keep them apart because their mitochondria and nucleus training sets leave each other's
  structure unlabelled). Run each specialist only on its own structure, as µSAM2's best case there; the generalists stay
  the main comparison. Same interactive path; the specialists' parameter family only changes automatic segmentation.
- Install: `pip install -e ".[usam2]"` (the packages the inference path imports), then
  `pip install --no-deps micro_sam==2.0.1`. With its dependencies, micro_sam would add napari / PyQt6 / bioimageio /
  trackastra, a second distribution of the `sam2` module and `segment-anything-py` in place of the `segment_anything`
  that `sam` and `medsam` use.
- Follows the release's 3D interactive evaluation (`micro_sam/v2/evaluation/inference.py`): micro_sam's video
  predictor (`get_sam2_model(..., input_type="videos")`; corrected frames become conditioning frames, as in training);
  the whole volume encoded (`precompute_image_embeddings(..., ndim=3)`: 2nd / 98th percentile of the volume, from at
  most 32 evenly spaced slices, to [0, 1], longest side resized to 1024 and padded to a square, ImageNet mean / std;
  no CT window), then `init_state`; the initial prompt is one `add_new_points_or_box` call on its slice, every later click its own call with
  `clear_old_points=False` on the same state (SAM 2 feeds back the previous logits of the slice); after every step
  forward propagation, backward only if the forward pass did not cover the volume (slices of both passes keep the
  forward result); logits > 0, cropped from the padded square.
- Large slices: tiled as micro_sam's tool does (2.0.1, `resolve_default_tiling`, the rule of every micro_sam entry
  point). A volume whose slices are larger than 768 px in y or x is encoded in in-plane tiles of 512 px with 128 px
  overlap (embeddings in an on-disk zarr below `$MICROSAM_CACHEDIR`, streamed; up to ~30 GB for the largest volumes,
  so point it to a local disk) and segmented with micro_sam's `TiledPromptableSegmentation3D`: an object is segmented
  in the tiles that hold one of its prompts and stitched from the tiles' inner blocks. The prompts are pushed in the
  same order as above and propagated through the whole volume (no early stop); that class skips a click identical to
  one already on its slice. Volumes with smaller slices take the untiled path above (bit-identical to it).
- Benchmark choices / limitations: prompts come from the interbench strategies, not from upstream's click protocol
  (one positive and one negative click on the worst slice per step). Boxes must be 2D boxes on one axial slice and
  positive; 3D, coronal or sagittal boxes and negative boxes raise. Boxes become upstream's `(y0, x0, y1, x1)` with
  exclusive ends and pushed as `add_box_prompts` does (the box alone, then the slice's earlier clicks again). Points
  and boxes only, the prompt types µSAM2 supports.
- Timing: startup = loading the weights (micro_sam uses no torch.compile). `set_image` is the per-image
  initialization (encoding the volume + `init_state` or the tiled segmenter) and runs for every target, as
  nnInteractive's `set_image` preprocesses for every target (upstream encodes a volume once for all its objects; the
  result is the same). Embeddings on the model's device only (upstream default: all visible GPUs). `predict` covers
  adding the prompts and the full propagation. `warmup()`: two dummy targets with a click and a correction each, one
  on 32 slices (micro_sam's largest encoder batch) and one of 2 x 2 tiles for the tiled path; a job's first
  box target was then as fast as a repeated one. `release()`: drops the state and embeddings, then upstream's
  `_free_device_memory` (gc, CUDA cache, glibc heap trim) as its `reset_predictor` does. micro_sam sizes the encoder
  batch and the per-slice feature cache from the free VRAM, so freeing the CUDA cache gives every target the same
  sizes as a fresh process (16 slices per batch on an L40S, 8 on a 24 GB card).
- Host memory: the embeddings of a volume take about 17 MB per slice (8.4 GB for 496 slices, both sizes) and
  encoding peaks at about 2.3x that (19 GB for 496 slices), so jobs on volumes of ~1000 slices need ~48 GB.
- References: Archit et al., Segment Anything for Microscopy 2 (bioRxiv 10.64898/2026.11.12.766082);
  computational-cell-analytics/micro-sam v2.0.1 `micro_sam/v2/evaluation/inference.py`
  (`run_interactive_segmentation_3d`, `_get_iteratively_prompted_segmentation_per_image_dir`),
  `micro_sam/v2/prompt_based_segmentation.py` (`PromptableSegmentation3D`, `TiledPromptableSegmentation3D`),
  `micro_sam/v2/util.py` (`FINETUNED_MODELS`, `get_sam2_model`, `precompute_image_embeddings`,
  `resolve_default_tiling`).

### `medsam2`: MedSAM2
- **Strategies:** points `3d__axial__axial_error` (mixed positive/negative corrections); boxes `3d_single_slice__axial`.
- Weights: `MedSAM2_latest.pt`, SAM 2.1 hiera-tiny at 512 px, with the official
  post-processing overrides.
- Intensity: CT window WL 40 / WW 400 (soft tissue; upstream scripts take dataset-specific
  windows); non-CT 0.5/99.5 percentiles of voxels > 0 with zero voxels reset to 0; uint8; RGB,
  Pillow default (bicubic) resize to 512, /255, ImageNet normalisation. Inference under
  `torch.autocast(bfloat16)`.
- Forward pass, reset, reverse pass, OR, as upstream. All accumulated clicks are re-added
  each step (MedSAM2 has no upstream multi-round refinement). Logits > 0; no
  largest-connected-component filter, no orientation flip.
- Notes: MedSAM2 was trained with a box as initial prompt (points only as corrections), so
  point-only prompting is outside its training setup. Boxes as for `sam2video` (axial only).
- The predictor is the SAM 2 package's video predictor, through `SAM2VideoPredictorNPZ` (as in MedSAM2's code), not the
  older copy of SAM 2 bundled in MedSAM2's repository.
- References (line numbers at MedSAM2 commit 332f30d, whose model config is identical at the pinned 0037c91):
  bowang-lab/MedSAM2 `medsam2_infer_3D_CT.py` (L220-224,
  L152, L256-283), `examples/infer_CT_LUNA25.py` (L80-102, L123, L172),
  `medsam2_infer_CT_lesion_npz_recist.py`; MedSAM2 paper (arXiv:2504.03600).

### `sammed3d`: SAM-Med3D
- **Strategies:** points `3d__axial__axial_error` (no boxes).
- Weights: `sam_med3d_turbo.pth` (the release the official README recommends).
- Axis order as upstream TorchIO `ToCanonical`: the canonical volume is transposed to
  (X, Y, Z) (spacing reversed), clicks mapped (z, y, x) -> (x, y, z), output transposed back.
- Resampled to 1.5 mm; a 128³ crop fixed at the first click, z-normalised on its foreground
  (> 0); no intensity clipping. Accumulated clicks + previous low-res logits as upstream;
  threshold `sigmoid > 0.5` (logits > 0).
- Benchmark choices / limitations: the upstream evaluation centres the crop on the GT box
  (GT leakage); we centre it on the first click and never re-crop, so later clicks outside
  the crop are dropped (fallback: one positive click at their mean).
- The network code comes from the pinned commit 1ebf2fe. The click handling follows `utils/infer_utils.py`, which
  first appears in a later commit (7cead58). The evaluation script at the pinned commit passes only the newest click.
- References: uni-medical/SAM-Med3D `utils/infer_utils.py` at 7cead58 (L43-51, L145-161, L177-179,
  L257-270), `readme.md` (turbo checkpoint).

### `segvol`: SegVol
- **Strategies:** points `3d__axial__axial_fn_error` (positive corrections only); boxes `box__static__3d__3d`.
- Official zoom-out / zoom-in pipeline: ForegroundNorm, MinMax, CropForeground, resize to the
  zoom-out grid, sliding-window zoom-in (no spacing resampling, as upstream).
- A prompt with both points and boxes raises an error (upstream asserts `not (use_box and use_point)`). Only the
  last box is used. Negative clicks act in the zoom-out stage only. The zoom-in stage samples
  positive points from the user's positive clicks plus a box from the zoom-out prediction,
  all as upstream. `torch.manual_seed(42)` per predict for determinism.
- Clicks are clamped into the volume before the binary point map of a zoom-in window is built (a runtime patch of
  upstream `build_binary_points`, which would otherwise index outside the window).
- Checkpoint loaded with `strict=True` as upstream, after reconciling two library-version
  differences (transformers >= 5 `text_model.` prefix, MONAI >= 1.4 unused cross-attention
  modules). Any other mismatch raises an error.
- References: BAAI-DCAI/SegVol `inference_demo.py` (`main` L196), `utils/monai_inferers_utils.py`.

### `vista3d`: VISTA3D
- **Strategies:** points `3d__axial__axial_error` (no boxes).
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

### `nninteractive` / `nninteractive_3dbbox`: nnInteractive
- **Strategies:** points `3d__axial__axial_error`; boxes `3d_single_slice__axial` (`nninteractive`) and `box__static__3d__3d` (`nninteractive_3dbbox`); the paper's prompt-type comparison also lasso, scribble, lasso then scribble and random prompts.
- Our own method, run through the `nnInteractive` inference session
  (`use_torch_compile=True`, `torch_n_threads=8`); `set_image` resets the interactions and
  preprocesses in the background. The session does not use the spacing (voxel space).
- Interactions are added incrementally: points and boxes with `include_interaction` = label
  (positive includes, negative excludes); boxes get exclusive ends (+1); lasso and scribble
  prompts via `add_lasso_interaction` / `add_scribble_interaction` (nnInteractive only).
  `np.random.seed(0)` per target.
- One prediction per step. nnInteractive centres a prediction on the interaction added last, so a step with several
  points (paired clicks, `point_pair__…`) adds its negative points first and the prediction is centred on the positive
  click. The paper's µSAM2 comparison runs the µSAM2 point and box strategies (see `usam2_t` / `usam2_l`) with both
  nnInteractive models.
- `nninteractive_v1` is the same wrapper with `nnInteractive_v1.0`, the paper's pre-release model, published with the
  nnInteractive preprint (the checkpoint Archit et al. used as nnInteractive baseline in the µSAM2 preprint).
- `nninteractive_3dbbox` is the same wrapper with the 3D-box checkpoint (`nnInteractive_v2.0_3DBBox`, not
  published), used for the static 3D-box runs (`box__static__3d__3d`).
- Timing: startup includes the session's own warm-up at load (`torch.compile`, cuDNN autotuning; nnInteractive
  >= 2.2); after it, a job's first point / box / lasso / scribble target was as fast as a repeated one, so the
  wrapper needs no benchmark warm-up. `set_image` waits for the background preprocessing, so it is the per-image
  initialization. The 8 torch threads differ from the other models (`OMP_NUM_THREADS=1` in the job environment).
