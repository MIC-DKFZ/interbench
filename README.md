# interbench

A benchmark framework for evaluating interactive 3D medical image segmentation models. Supports static prompting (points, boxes), interactive refinement loops (corrective clicks), multiple prompt strategies, and automated evaluation with Dice scoring.

## Quick Start

```bash
# Install (core only)
pip install -e .

# Install with specific model dependencies
pip install -e ".[sam,nninteractive]"

# Install everything
pip install -e ".[all]"
```

### Environment Variables (required)

| Variable | Purpose |
|----------|---------|
| `INTERBENCH_DATA` | Root folder with nnU-Net-style datasets |
| `INTERBENCH_MODELS` | Folder containing model checkpoints |
| `INTERBENCH_RESULTS` | Output folder for predictions & results |

```bash
export INTERBENCH_DATA=/path/to/datasets
export INTERBENCH_MODELS=/path/to/checkpoints
export INTERBENCH_RESULTS=/path/to/results
```

---

## CLI

```bash
interbench <command> [options]
# or
python -m interbench <command> [options]
```

| Command | Description | Key Flags |
|---------|-------------|-----------|
| `run` | Run inference, save predictions | `-c config.yaml` |
| `evaluate` | Compute metrics from saved predictions | `-c config.yaml`, `--workers N` |
| `pool` | Aggregate into summary CSVs & plots | `-c config.yaml`, `--results-dir /path` |
| `all` | Run + evaluate + pool in sequence | `-c config.yaml`, `--workers N` |

Typical workflow:

```bash
interbench all -c configs/interactive_point/interactive_centroid_5steps_Dataset140_s42.yaml --workers 8
```

---

## Config Files

YAML configs in `configs/`. Organised into sub-folders by experiment type.

```yaml
seeds: [42]

models:
  - nninteractive
  - sam

datasets:
  - identifier: 140          # nnU-Net dataset ID (matches Dataset140_*)
    excluded_labels: [0]      # labels to skip (default: [0] = background)

prompting:
  prompt_strategies:
    - centroid_3d
    - centroid_3d_interactive_5steps

debug: false                  # true → only first image per dataset
overwrite: false              # true → re-run existing predictions
```

**Config folders:**
- `configs/interactive_point/` — interactive refinement experiments (per-dataset)
- `configs/jittered_point/` — EDT-based jittered point experiments
- `configs/jittered_box/` — jittered bounding box experiments
- `configs/static_point/`, `configs/static_box/` — static prompt baselines

---

## Dataset Format

Follows the nnU-Net dataset layout under `$INTERBENCH_DATA`:

```
Dataset140_Name/
├── dataset.json                # standard nnU-Net label dictionary
├── dataset_interbench.json     # (optional, preferred) custom label dict
├── imagesTr/
│   ├── case001_0000.nii.gz
│   └── ...
└── labelsTr/
    ├── case001.nii.gz
    └── ...
```

Images are loaded and reoriented to canonical (RAS → Z,Y,X) space. Predictions are saved back in the original orientation.

---

## Available Models

| Name | Dim | Prompt Types | Checkpoint |
|------|-----|-------------|------------|
| `nninteractive` | 3D | points, boxes_3d | `nnInteractive_v1.0` |
| `sam` | 2D | points, boxes_2d | `sam_vit_h_4b8939.pth` |
| `sam2` | 2D | points, boxes_2d | HuggingFace (runtime) |
| `medsam` | 2D | boxes_2d | `medsam_vit_b.pth` |
| `medsam2` | 3D | points, boxes_3d, boxes_2d | `MedSAM2_latest.pt` |
| `sam2video` | 3D | points, boxes_3d, boxes_2d | HuggingFace (runtime) |
| `sammed2d` | 2D | points, boxes_2d | `sam-med2d_b.pth` |
| `sammed3d` | 3D | points | `sam_med3d.pth` |
| `sammed3d_turbo` | 3D | points | `sam_med3d_turbo.pth` |
| `segvol` | 3D | points, boxes_3d | `SegVol_v1.pth` |
| `vista3d` | 3D | points | `model.pt` |
| `scribbleprompt` | 2D | points, boxes_2d | `ScribblePrompt_unet_v1_nf192_res128.pt` |

Place checkpoints in `$INTERBENCH_MODELS/`. Models are loaded lazily — only dependencies for the requested model need to be installed.

---

## Prompt Strategies

All strategies are registered in `src/interbench/prompts/strategies.py`.

### Static (single prediction, no refinement)

**Points:**

| Strategy | Dim | Description |
|----------|-----|-------------|
| `centroid_3d` | 3D | 3D centroid of the GT object |
| `1_point_3d` / `5_points_3d` / `10_points_3d` | 3D | N random FG points |
| `center_point_per_slice` | 2D | Center of largest CC per slice |
| `1_point_per_slice` / `5_points_per_slice` / `10_points_per_slice` | 2D | N random FG points per slice |
| `pos_neg_5_per_slice` | 2D | 5 mixed pos/neg points per slice |
| `edt_center_3d` / `edt_center_3d_noise_05` / `edt_center_3d_noise_10` | 3D | EDT-weighted center (±noise σ) |
| `edt_center_per_slice` / `edt_center_per_slice_noise_05` / `edt_center_per_slice_noise_10` | 2D | EDT center per slice (±noise σ) |

**Boxes:**

| Strategy | Dim | Description |
|----------|-----|-------------|
| `box_3d` | 3D | Tight 3D bounding box |
| `box_3d_jitter` / `_mild` / `_heavy` | 3D | Jittered 3D box (varying noise) |
| `box_per_slice` | 2D | Tight 2D box per slice |
| `box_from_3d_per_slice` | 2D | 3D box projected per-slice |
| `box_2d_middle_slice` | 3D | Single 2D box on the middle slice |

### Interactive (iterative refinement with corrective clicks)

| Strategy | Dim | Steps | Correction Type |
|----------|-----|-------|-----------------|
| `centroid_3d_interactive_5steps` / `_2steps` | 3D | 5 / 2 | Random misclassified voxel (pos+neg) |
| `centroid_3d_pos_only_5steps` / `_2steps` | 3D | 5 / 2 | Random FN voxel (positive only) |
| `centroid_3d_cc_interactive_5steps` | 3D | 5 | Largest error CC centroid |
| `center_point_per_slice_interactive_5steps` / `_2steps` | 2D | 5 / 2 | Per-slice misclassified voxel |
| `center_point_per_slice_pos_only_5steps` / `_2steps` | 2D | 5 / 2 | Per-slice positive only |
| `center_point_per_slice_cc_interactive_5steps` | 2D | 5 | Per-slice largest CC |
| `1_point_3d_interactive_5steps` | 3D | 5 | Random misclassified voxel |
| `1_point_per_slice_interactive_5steps` | 2D | 5 | Per-slice misclassified voxel |

---

## Results Structure

```
$INTERBENCH_RESULTS/
├── {model}/Dataset{NNN}/{strategy}/seed{N}/
│   ├── {case}_label{L}_pred.nii.gz
│   ├── {case}_label{L}_prompt.json
│   ├── {case}_label{L}_meta.json
│   └── results.json                        # written by evaluate
│
│   # Interactive strategies additionally have:
│   ├── iter_0/ ... iter_5/
│   │   ├── {case}_label{L}_pred.nii.gz
│   │   ├── ...
│   │   └── results.json
│
├── pooled_results.json       # written by pool
├── summary.json
├── dice_summary.csv
├── time_summary.csv
├── interactive_summary.csv
└── PLOTS/
    ├── dice_heatmap.pdf
    ├── timing_bar.pdf
    └── interactive_*.pdf
```

---

## Project Layout

```
src/interbench/
├── runner.py              # CLI entry point & benchmark loop
├── config.py              # YAML config loading, env var resolution
├── models/
│   ├── base.py            # InteractiveModel ABC
│   ├── registry.py        # Model registry & lazy loading
│   ├── *.py               # One file per model wrapper
│   └── utils/             # Vendored model-specific code (SAM, SegVol, etc.)
├── prompts/
│   ├── types.py           # Prompt dataclass (points, boxes, mask)
│   ├── strategies.py      # All prompt strategy definitions & registry
│   ├── points.py          # Point generation & merge_prompts()
│   ├── boxes.py           # Box generation & jittering
│   └── scribbles.py       # Scribble generation (unused currently)
├── evaluation/
│   ├── evaluate.py        # Per-setting metric computation
│   ├── metrics.py         # Dice, NSD implementations
│   └── pool_results.py    # Result aggregation, CSV/plot generation
└── io/
    ├── datasets.py        # Dataset discovery & label handling
    ├── loading.py         # NIfTI loading + canonical reorientation
    └── saving.py          # NIfTI/JSON saving utilities
```

---

## Adding a New Model

1. Create `src/interbench/models/mymodel.py`
2. Subclass `InteractiveModel` and implement:

```python
from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model

@register_model
class MyModel(InteractiveModel):
    name = "mymodel"
    dim = 3                                    # 2 or 3
    supported_prompt_types = {"points", "boxes_3d"}
    default_checkpoint = "my_checkpoint.pth"   # relative to $INTERBENCH_MODELS

    def _load_model(self):
        # Load weights from self.checkpoint_path onto self.device
        ...

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        # Preprocess & cache the volume (D, H, W) float array
        ...

    def predict(self, prompt):
        # prompt.points: (N, 3) ijk coords, prompt.point_labels: (N,)
        # prompt.boxes_3d: (min_ijk, max_ijk) or None
        # prompt.mask: previous logits (interactive) or None
        # Return: (binary_pred [D,H,W] uint8, logits_or_None)
        ...
```

3. Add entry to `registry.py`'s `_MODELS` dict
4. Add optional dependencies to `pyproject.toml` if needed

## Adding a New Strategy

Edit `src/interbench/prompts/strategies.py`:

1. Create a new class inheriting from `StaticPromptStrategy` or `InteractivePointStrategy`
2. Implement `generate(gt_binary, seed)` (and `generate_correction(prev_pred, gt_binary, seed)` for interactive)
3. Add it to the `_ALL_STRATEGIES` list at the bottom of the file

---

## Notes

- **2D vs 3D models:** 2D models (SAM, SAM2, etc.) run per-slice inference automatically. 3D models receive the full volume. Strategy dim must match model dim.
- **Interactive loop:** `runner.py` accumulates all correction points across steps via `merge_prompts()` and passes previous logits as `prompt.mask`. Models can use or ignore the mask.
- **Parallel evaluation:** `evaluate` uses multiprocessing with `--workers`. Inference (`run`) is sequential (GPU-bound).
- **Reproducibility:** Seeds control prompt generation (point sampling, box jittering). Model inference is deterministic given the same prompt.
