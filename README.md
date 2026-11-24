# interbench

Benchmark framework for interactive 3D medical image segmentation models. It supports static prompts, perturbed prompts, iterative refinement with points or bounding boxes, Dice evaluation, CSV result collection, and napari-based prompt visualization.

## Quick Start

```bash
# Core package
pip install -e .

# Install selected model dependencies
pip install -e ".[sam,nninteractive]"

# Install all optional model dependencies
pip install -e ".[all]"
```

Required environment variables:

| Variable | Purpose |
| --- | --- |
| `INTERBENCH_DATA` | Root folder containing nnU-Net-style datasets |
| `INTERBENCH_MODELS` | Root folder containing model checkpoints |
| `INTERBENCH_RESULTS` | Root folder for predictions, prompts, metadata, and results |

```bash
export INTERBENCH_DATA=/path/to/datasets
export INTERBENCH_MODELS=/path/to/checkpoints
export INTERBENCH_RESULTS=/path/to/results
```

## CLI

```bash
interbench <command> [options]
python -m interbench <command> [options]
```

| Command | Description | Common flags |
| --- | --- | --- |
| `run` | Run inference and save predictions, prompts, and metadata | `-c config.yaml`, `--results-dir DIR`, `--export-workers N`, `--export-queue N` |
| `evaluate` | Compute metrics from saved predictions | `-c config.yaml`, `--workers N` |
| `pool` | Collect `results.json` files into summary CSVs | `--results-dir DIR`, `--overwrite` |
| `all` | Run inference, evaluate, and collect CSV summaries | `-c config.yaml`, `--workers N`, `--overwrite-summaries` |

Example:

```bash
interbench all -c configs/points_interactive/sam_points_s42.yaml --workers 8
```

For evaluating already finished result folders directly:

```bash
python src/interbench/evaluation/evaluate_dirs.py \
  --results-root "$INTERBENCH_RESULTS" \
  --require-expected-file-count \
  --workers 16 \
  --collect-results
```

For collecting CSV summaries only:

```bash
python src/interbench/evaluation/collect_results.py \
  --results-root "$INTERBENCH_RESULTS" \
  --overwrite
```

## Config Files

Configs live in `configs/` and are grouped by prompt family:

| Folder | Purpose |
| --- | --- |
| `configs/points/` | Static point prompts |
| `configs/points_interactive/` | Interactive point refinement |
| `configs/points_perturbed/` | Perturbed point prompts |
| `configs/boxes/` | Static bounding-box prompts |
| `configs/boxes_interactive/` | Interactive bounding-box refinement |
| `configs/boxes_perturbed/` | Perturbed bounding-box prompts |
| `configs/archive/` | Old configs kept for reference |

Example:

```yaml
seeds: [42]

models:
  - nninteractivev2

datasets:
  - identifier: 140
    excluded_labels: [0]

prompting:
  prompt_strategies:
    - box_2d_middle_slice_from_3d_interactive_5steps
    - box_2d_middle_slice_from_3d_interactive_positiveonly_5steps

debug: false
overwrite: false
```

## Dataset Format

Datasets follow the nnU-Net layout under `$INTERBENCH_DATA`:

```text
Dataset140_Name/
├── dataset.json
├── dataset_interbench.json
├── imagesTr/
│   ├── case001_0000.nii.gz
│   └── ...
└── labelsTr/
    ├── case001.nii.gz
    └── ...
```

`dataset_interbench.json` is optional and preferred when custom label mappings are needed. Images and labels are loaded in canonical `(Z, Y, X)` voxel space; predictions are saved back in the original image orientation.

## Available Models

The model table below reflects the current wrappers and their declared prompt support. A wrapper may still ignore unsupported prompt labels internally unless the model file explicitly implements them.

| Model | Dim | Prompt types | Default checkpoint |
| --- | --- | --- | --- |
| `medsam` | 2D | boxes_2d | `medsam_vit_b.pth` |
| `medsam2` | 3D | points, boxes_3d, boxes_2d | `MedSAM2_latest.pt` |
| `nninteractive` | 3D | points, boxes_2d, mask | `nnInteractive_v1.0` |
| `nninteractivev2` | 3D | points, boxes_3d, boxes_2d, mask | `nnInteractive_v2.0` |
| `nninteractive_dev` | 3D | points, boxes_2d, mask | `nnInteractive_dev` |
| `sam` | 2D | points, boxes_2d | `sam_vit_h_4b8939.pth` |
| `sam2` | 2D | points, boxes_2d | HuggingFace/runtime |
| `sam2video` | 3D | points, boxes_3d, boxes_2d | HuggingFace/runtime |
| `sam3` | 2D | points, boxes_2d | `sam3/` (snapshot of the gated `facebook/sam3`), else HuggingFace |
| `sam3video` | 3D | points, boxes_3d, boxes_2d | as `sam3`; wrapper only, not run on the benchmark |
| `usam2_t`, `usam2_l` | 3D | points, boxes_2d (axial), lasso (axial) | `usam2/hvit_t_cells.pt`, `usam2/hvit_l_cells.pt`, else micro_sam's registry (µSAM2); not run on the benchmark yet |
| `sammed2d` | 2D | points, boxes_2d | `sam-med2d_b.pth` |
| `sammed3d` | 3D | points | `sam_med3d.pth` |
| `scribbleprompt` | 2D | points, boxes_2d | `ScribblePrompt_unet_v1_nf192_res128.pt` |
| `segvol` | 3D | points, boxes_3d | `SegVol_v1.pth` |
| `vista3d` | 3D | points | `model.pt` |

Model classes are registered lazily through `src/interbench/models/registry.py`.

## Prompt Representation

The canonical prompt type is `Prompt` in `src/interbench/prompts/prompt_types.py`.

| Field | Meaning |
| --- | --- |
| `points`, `point_labels` | Point coordinates and labels, where `1` is foreground and `0` is background |
| `boxes_3d`, `boxes_3d_label` | One 3D box and its foreground/background label |
| `boxes_2d`, `boxes_2d_labels` | Slice-indexed 2D boxes and their labels |
| `mask` | Previous logits or mask for models that support iterative state |

Interactive prompts are accumulated with `merge_prompts()`. Points are concatenated. 2D boxes are merged by slice with newer corrections replacing older boxes on the same slice. 3D boxes, 3D labels, and masks prefer the newer prompt when present.

## Prompt Strategies

Strategies are defined in `src/interbench/strategies/` and registered in `src/interbench/strategies/registry.py`.

Static point strategies:

| Strategy | Dim | Description |
| --- | --- | --- |
| `point_3d_centroid` | 3D | Centroid of the foreground object |
| `point_3d_edt_center` | 3D | EDT center of the foreground object |
| `points_2d_centroid_per_slice` | 2D | One centroid point per active slice |
| `points_2d_edt_center_per_slice` | 2D | One EDT-center point per active slice |

Perturbed point strategies:

| Strategy pattern | Dim | Description |
| --- | --- | --- |
| `point_3d_edt_center_perturbed_{low,medium,high}` | 3D | EDT center with perturbation strength |
| `points_2d_edt_center_per_slice_perturbed_{low,medium,high}` | 2D | Per-slice EDT centers with perturbation strength |

Static box strategies:

| Strategy | Dim | Description |
| --- | --- | --- |
| `box_3d` | 3D | Tight foreground 3D bounding box |
| `boxes_2d_per_slice` | 2D | Tight 2D box per active slice |
| `boxes_2d_per_slice_from_3d` | 2D | Projected 3D box as one 2D box per active slice |
| `box_2d_middle_slice` | 3D | One 2D box on the middle foreground slice |
| `box_2d_middle_slice_from_3d` | 3D | Middle-slice 2D box from the 3D box extent |

Perturbed box strategies add `_perturbed_low`, `_perturbed_medium`, or `_perturbed_high` to each static box strategy name.

Interactive point strategies:

| Strategy pattern | Dim | Correction behavior |
| --- | --- | --- |
| `point_3d_centroid_interactive_5steps` | 3D | Initial centroid, then one misclassified voxel per step |
| `point_3d_edt_center_interactive_5steps` | 3D | Initial EDT center, then one misclassified voxel per step |
| `points_2d_centroid_per_slice_interactive_5steps` | 2D | Initial per-slice centroids, then one misclassified point per active slice |
| `points_2d_edt_center_per_slice_interactive_5steps` | 2D | Initial per-slice EDT centers, then one misclassified point per active slice |
| `*_interactive_positiveonly_5steps` | 2D/3D | Uses false-negative corrections only |

Interactive box strategies:

| Strategy pattern | Dim | Correction behavior |
| --- | --- | --- |
| `box_3d_interactive_5steps` | 3D | 3D box over the largest connected FN or FP error component |
| `boxes_2d_per_slice_interactive_5steps` | 2D | One 2D box per slice over the largest connected FN or FP error area |
| `boxes_2d_per_slice_from_3d_interactive_5steps` | 2D | 3D largest-error component projected to per-slice 2D boxes |
| `box_2d_middle_slice_interactive_5steps` | 3D | One middle-slice box over the largest connected FN or FP error area |
| `box_2d_middle_slice_from_3d_interactive_5steps` | 3D | Middle-slice box from the largest 3D error component |
| `*_interactive_positiveonly_5steps` | 2D/3D | Uses false-negative boxes only |

For box labels, `1` means positive/foreground and `0` means negative/background. Positive-only strategies should be used for models that accept boxes but do not support negative box interactions.

## Napari Visualization

Two helper widgets are available:

```bash
python scripts/napari_prompt_widget.py
python scripts/napari_interactive_prompt_widget.py
```

`napari_prompt_widget.py` visualizes static prompt generation from a labels layer. `napari_interactive_prompt_widget.py` visualizes the initial prompt and the next correction prompt, optionally using a prediction layer or a generated deformed mask.

Visualization conventions:

| Prompt | Visualization |
| --- | --- |
| Positive points | Green for correction points, yellow for initial points |
| Negative points | Red for correction points, yellow for initial points |
| Positive 2D boxes | Green polygon outlines |
| Negative 2D boxes | Red polygon outlines |
| Positive 3D boxes | Green label overlay |
| Negative 3D boxes | Red label overlay |

The interactive widget is useful for checking whether a strategy is producing the intended correction target before running large experiments.

## Results Structure

Inference writes one folder per model, dataset, strategy, and seed:

```text
$INTERBENCH_RESULTS/
└── {model}/Dataset{NNN}/{strategy}/seed{N}/
    ├── {case}_label{L}_pred.nii.gz
    ├── {case}_label{L}_prompt.json
    ├── {case}_label{L}_meta.json
    └── results.json
```

Interactive strategies write one folder per iteration:

```text
$INTERBENCH_RESULTS/
└── {model}/Dataset{NNN}/{strategy}/seed{N}/
    ├── iter_0/
    ├── iter_1/
    └── ...
```

`collect_results.py` writes:

| File | Meaning |
| --- | --- |
| `summary.csv` | Static-result means per model, dataset, and strategy |
| `summary_interactive.csv` | Interactive-result means per model, dataset, strategy, and iteration |
| `dice_summary.csv` | Static Dice pivot table |
| `time_summary.csv` | Static prediction-time pivot table |
| `dice_summary_interactive.csv` | Interactive Dice pivot table over iterations |
| `time_summary_interactive.csv` | Interactive prediction-time pivot table over iterations |

## Project Layout

```text
src/interbench/
├── runner.py                  # CLI entry point and benchmark loop
├── config.py                  # YAML loading and env var resolution
├── models/                    # Model wrappers and model registry
├── prompts/                   # Prompt dataclass and prompt-generation helpers
├── strategies/                # Strategy classes and strategy registry
├── evaluation/                # Metric evaluation and result collection
├── plotting/                  # Plotting helpers for collected CSVs
├── io/                        # Dataset loading, orientation handling, and saving
└── archive/                   # Deprecated code kept for reference
```

## Adding a New Model

1. Create `src/interbench/models/mymodel.py`.
2. Subclass `InteractiveModel`.
3. Decorate the class with `@register_model`.
4. Add a default checkpoint entry in `CHECKPOINT_REGISTRY` if needed.
5. Add optional dependencies to `pyproject.toml` if the wrapper needs them.
6. Import the module in `_register_all()` in `src/interbench/models/registry.py`.

```python
from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model


@register_model
class MyModel(InteractiveModel):
    name = "mymodel"
    dim = 3
    supported_prompt_types = {"points", "boxes_3d"}

    def _load_model(self):
        ...

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        ...

    def predict(self, prompt):
        ...
```

## Adding a New Strategy

1. Add a class in one of the files under `src/interbench/strategies/`, or create a new strategy module.
2. Inherit from `PromptStrategy` for static strategies or from one of the interactive base classes in `points_interactive.py` or `boxes_interactive.py`.
3. Implement `generate(gt, seed)` and, for interactive strategies, `generate_correction(pred, gt, seed)`.
4. Add the strategy class to `ALL_STRATEGIES` in `src/interbench/strategies/registry.py`.
5. Add or update configs that reference the strategy name.

## Current Code Notes

- `run` writes predictions from a pool of worker processes (`--export-workers`, default 6; `--export-queue`, default 4, bounds RAM). The workers pause during every timed `set_image` / `predict`, and each timed call starts after 20 ms of idle time (`SETTLE_BEFORE_TIMING_S` in `runner.py`), so measured times do not depend on what the process did just before.
- `interbench pool` now uses `evaluation.collect_results.process_results`; plotting is handled separately under `src/interbench/plotting/`.
- `evaluate_dirs.py --require-expected-file-count` only evaluates folders whose meta, prediction, and prompt counts match `DATASET_LEN`.
- Interactive refinement now supports both point and box corrections. Models may still differ in whether they use negative box labels.
- `sammed3d_turbo` has a checkpoint registry entry but no active model wrapper class. Add a wrapper before documenting or running it as a model.
