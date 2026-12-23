# interbench

**Fair benchmarking of interactive 3D segmentation.**

interbench compares interactive segmentation methods for 3D images under identical conditions. It simulates a user
from the reference annotation: an initial prompt (a point, box, lasso or scribble), then a fixed number of
corrections, each placed in the largest remaining error. Every method receives the same images and the same prompts,
its inference time is measured the same way, and all results are scored and aggregated the same way.

interbench was built for the benchmark of the nnInteractive paper
([arXiv:2503.08373](https://arxiv.org/abs/2503.08373)) and is meant to be used beyond it: with other methods, other
datasets and other prompting protocols. Everything specific to the paper (its run recipes, result tables and figure
code) is in [`paper/nninteractive/`](paper/nninteractive/README.md).

## Features

- **13 methods, one interface.** SAM, SAM 2.1, SAM 3, MedSAM, SAM-Med2D and ScribblePrompt (2D methods, prompted
  slice by slice), and SAM 2.1 and SAM 3 in video mode, MedSAM2, SAM-Med3D, SegVol, VISTA3D, µSAM2 and nnInteractive
  (volumetric methods). Each wrapper follows the method's official inference code.
- **Simulated prompts.** Points, 2D and 3D boxes, lassos and scribbles, positive and negative, either as one static
  prompt or as an initial prompt followed by corrections. 85 prompt strategies are registered, and new ones are a
  small class each.
- **Metrics.** Dice per object, optionally the normalized surface distance (tolerance in mm or in voxels), the
  inference time of every step, and the area under the refinement curve.
- **Large runs.** Recipe files describe many runs at once. `interbench jobs` turns them into job lists for any
  scheduler, runs can be split into shards and resume where they stopped.
- **Regression tests.** CPU tests run in seconds, and the GPU tests check every model wrapper in a few minutes.

## What makes the comparison fair

- **Same inputs.** interbench gives every method the images as they are. It does not crop, tile or resample them for
  any method. Each method does its own preprocessing as in its official inference code, including the crops or tiles
  some of them use (SAM-Med3D, µSAM2). Deviations from the official code and other benchmark choices are documented
  per model in [`src/interbench/models/README.md`](src/interbench/models/README.md).
- **Same prompts.** Prompts are simulated deterministically from the reference annotation, with a seed per object
  derived from the run seed, dataset, strategy, case and label. All methods get the same initial prompt for a strategy,
  and every correction is derived by the same rule from the method's own errors.
- **Same interaction budget.** An interactive strategy starts with one prompt and adds one correction per step, placed
  in the largest error of the previous prediction. 2D methods get one prompt on every slice that contains the target,
  and this is reported as such.
- **Same timing.** Each prediction is timed with CUDA synchronization, after a short idle pause and with the export of
  earlier predictions paused. What each method does inside the timed call is listed per model. Timed runs should each
  have a GPU to themselves, on the same GPU type for all methods (the paper's timed runs also used
  `OMP_NUM_THREADS=1`).
- **Same aggregation.** Dice per object, averaged over the objects of each image, then over the images of a dataset,
  then over datasets. Every dataset counts equally.

## Installation

interbench needs Python 3.12 or newer and PyTorch with CUDA for the model wrappers.

```bash
git clone https://github.com/MIC-DKFZ/interbench.git && cd interbench
pip install -e .                          # core: prompts, runner, evaluation, plots
pip install -e ".[sam,nninteractive]"     # the dependencies of the models you want to run
pip install -e ".[all,test]"              # everything
interbench fetch-upstream                 # official code of MedSAM, MedSAM2, SAM-Med2D, SAM-Med3D, SegVol, VISTA3D
```

Some methods are not installable packages. `interbench fetch-upstream` clones their official repositories at pinned
commits into `$INTERBENCH_UPSTREAM` (default `~/.cache/interbench/upstream`, see
[`src/interbench/models/upstream.py`](src/interbench/models/upstream.py)). µSAM2 additionally needs
`pip install --no-deps micro_sam==2.0.1`.

interbench reads three environment variables:

```bash
export INTERBENCH_DATA=/path/to/datasets       # datasets in the nnU-Net layout (see Datasets)
export INTERBENCH_MODELS=/path/to/checkpoints  # model weights, file names in src/interbench/models/registry.py
export INTERBENCH_RESULTS=/path/to/results     # predictions and results
```

Model weights are not distributed with interbench. Download them from the official releases, whose licenses and terms
of use apply (see [THIRD_PARTY.md](THIRD_PARTY.md)).

## Quick start

With a dataset `Dataset140_...` below `$INTERBENCH_DATA` and the nnInteractive weights below `$INTERBENCH_MODELS`:

```yaml
# config.yaml
seeds: [42]
models: [nninteractive]
datasets:
  - identifier: 140
prompting:
  prompt_strategies:
    - point__interactive__3d__axial__axial_error__10steps   # a point, then 10 corrective points
    - box__static__3d_single_slice__axial                   # one 2D box
```

```bash
interbench run -c config.yaml        # predictions of every model, strategy and object
interbench evaluate -c config.yaml   # Dice per object
interbench pool                      # summary tables per dataset and over datasets
interbench plot --summaries $INTERBENCH_RESULTS --out plots/
```

`interbench all -c config.yaml` does the first three steps in one go.

## Datasets

interbench benchmarks instance segmentation. Every object a user would segment on its own is one target, prompted and
scored on its own. Semantic labels therefore have to be split into objects first. For the paper, the lesion classes of
many datasets were split into connected components, for example one target per liver tumour in HCC-TACE-Seg. Targets
can also overlap: an organ is delineated as a whole, including the lesions inside it (the liver as the union of the
liver and tumour labels), while each lesion is a target as well. A label map holds one value per voxel, so such
datasets become two datasets with the same images, one with the organs and one with the lesions (the paper's
Dataset137 and Dataset139). interbench does not do this conversion, so prepare the labels accordingly.

Datasets follow the nnU-Net layout below `$INTERBENCH_DATA`:

```text
Dataset140_Name/
├── dataset.json                 # labels and channel_names (the modality, e.g. "CT")
├── dataset_interbench.json      # optional: label groups, e.g. {"labels": {"nodule": [4, 5]}}
├── imagesTr/case001_0000.nii.gz
└── labelsTr/case001.nii.gz
```

Every label value is one target object, and every object is prompted and evaluated on its own. Images are
single-channel NIfTI files (`_0000.nii.gz`), and a label file needs an image of the same shape. If
`dataset_interbench.json` exists, its `labels` replace those of `dataset.json`, so list every target there. A label can
list several values that are instances of one class, for example `{"labels": {"liver": 1, "nodule": [4, 5]}}`, and each
instance present in an image is then a target of its own. Label values in `excluded_labels` (default: the background,
0) are never targets. Images and labels are read in canonical `(Z, Y, X)` voxel space, and predictions are written back
in the original orientation of the image.

## Prompt strategies

A strategy name reads `<prompt>__<mode>__<placement>__<location>[__<correction>]__<N>steps`, for example
`point__interactive__3d__axial__axial_error__10steps`: a point on the axial slice with the largest cross-section of the
target, then 10 corrective points, each in the largest error on any axial slice.

| Part | Values | Meaning |
|---|---|---|
| prompt | `point`, `box`, `lasso`, `scribble` | one prompt type throughout |
| | `box_point`, `lasso_point` | a box or lasso first, points as corrections |
| | `lasso_then_scribble` | a lasso first, then scribbles as corrections |
| | `point_pair` | a positive and a negative point per correction |
| | `random` | a prompt type drawn at random at every step |
| mode | `static`, `interactive` | one prompt, or an initial prompt followed by corrections |
| placement | `3d` | one prompt for the whole volume: a point, or a 3D box with location `3d` |
| | `3d_single_slice` | a 2D prompt (box, lasso, scribble) on one slice of the volume |
| | `2d_slice_wise` | one prompt on every slice that contains the target (2D methods) |
| | `2d_per_slice__3d__interpolation_<K>parts` | static boxes on every slice of the target: the target is split along z into K parts, and each slice gets the in-plane box of its part (K = 1: the extent of the 3D bounding box on every slice) |
| location | `axial`, `coronal`, `sagittal` | the slice with the largest cross-section of the target in that plane |
| | `all_axes` | the slice with the largest cross-section over all three planes |
| | `3d`, `random` | the most interior voxel of the 3D target, or a random one |
| correction | `axial_error`, `all_axes_error` | in the largest error on one slice, in that plane or over all three planes |
| | `3d_error` | in the largest 3D connected component of the error |
| | `..._fn_error` | missed voxels only, so all corrections are positive |

Points are placed at the most interior voxel of the target or error region. A correction is positive where the
method missed the target and negative where it segmented background. All interactive strategies have 10 steps
(`point_pair` 5). [`src/interbench/strategies/README.md`](src/interbench/strategies/README.md) describes how each prompt
type is simulated and lists all registered strategies. A model runs a strategy only if it supports every prompt type the
strategy uses.

## Running a benchmark

A config lists seeds, models, datasets and prompt strategies, and every compatible combination of model and strategy
runs. Unknown keys and unknown model or strategy names are rejected when the config is read. The keys:

| Key | Default | Meaning |
|---|---|---|
| `seeds` | required | run seeds, from which the prompts are derived |
| `models` | required | model names (see Models) |
| `datasets` | required | list of `identifier` (the dataset ID), `excluded_labels` (default `[0]`) and `native_grid` |
| `prompting.prompt_strategies` | required | strategy names (see Prompt strategies) |
| `native_grid` (per dataset) | `false` | for data far from clinical scale (microscopy, small animals): models that resample to a fixed physical spacing run on the voxel grid instead |
| `compute_nsd` | `false` | also compute the normalized surface distance per object |
| `nsd_tolerance_mm` / `nsd_tolerance_voxels` | 2 mm | its tolerance, in mm (from the image spacing) or in voxels |
| `overwrite` | `false` | redo existing predictions and their evaluation |
| `debug` | `false` | run only the first image of each dataset, for a quick test |

```bash
interbench run -c config.yaml [--datasets 140] [--part 0 --nparts 4]   # inference, --part/--nparts split the cases
interbench evaluate -c config.yaml --workers 8 [--overwrite]           # Dice (and NSD) per object
interbench pool --results-dir $INTERBENCH_RESULTS                       # summary tables
interbench objects --results-dir $INTERBENCH_RESULTS --out objects.csv.gz   # every object's results as one table
interbench plot --summaries $INTERBENCH_RESULTS --out plots/              # refinement curves, Dice vs time, AUC
```

`run` skips objects whose predictions exist, so an interrupted run can simply be started again. `evaluate` skips
settings that are already evaluated, and `--overwrite` evaluates them again with the current settings (for example after
switching on NSD) without redoing the inference. `pool` writes into an existing output folder only with `--overwrite`.
NSD values are stored per object in `results.json` and per dataset in `results_summary.json`, and `interbench objects`
exports them. The `pool` tables hold Dice and times.

### Many runs and clusters

A recipe file names groups of datasets and lists which models and strategies run on them (see
[`src/interbench/jobs.py`](src/interbench/jobs.py), and the paper's
[`recipes.yaml`](paper/nninteractive/recipes.yaml) as an example). `interbench jobs` turns it into one config per
model and strategy and one `interbench run` command per model, strategy and dataset:

```bash
interbench jobs --recipes recipes.yaml --out jobs/ --results-dir $INTERBENCH_RESULTS [--parts parts.yaml]
interbench jobs --recipes recipes.yaml --out jobs/ --profile my_cluster.yaml   # also writes jobs/submit.sh
interbench pool --results-dir $INTERBENCH_RESULTS --recipes recipes.yaml --select main --output-dir summaries/main
```

`jobs.txt` holds plain commands for any scheduler. A cluster profile wraps them for a scheduler, and
[`examples/cluster_profiles/lsf_example.yaml`](examples/cluster_profiles/lsf_example.yaml) is a blueprint for LSF.
Runs whose inference times are compared (`timed: true` in a recipe) should each have a GPU to themselves, and all
methods should be timed on the same GPU type.

## Results

```text
$INTERBENCH_RESULTS/{model}/Dataset{NNN}/{strategy}/seed{N}/[iter_{k}/]
    {case}_label{L}_pred.nii.gz     prediction
    {case}_label{L}_prompt.json     the accumulated prompt
    {case}_label{L}_meta.json       case, label, seed, set_image_time_s, predict_time_s
    results.json                    per object: Dice, extent in slices (n_x, n_y, n_z), times   (evaluate)
    results_summary.json            per dataset: means over cases and over objects              (evaluate)
```

Interactive strategies write `iter_0` (the initial prompt) to `iter_{N}`. `pool` writes `summary.csv`,
`dice_summary.csv` and `time_summary.csv` for static strategies, and `dice_summary_interactive[_dense].csv` and
`time_summary_interactive[_dense].csv` for interactive ones, per dataset and averaged over datasets, with the area under
the refinement curve.

## Models

| Model | Type | Method |
|---|---|---|
| `sam`, `sam2`, `sam3` | 2D | Segment Anything 1, 2.1 and 3 (tracker head) |
| `medsam`, `sammed2d`, `scribbleprompt` | 2D | MedSAM, SAM-Med2D, ScribblePrompt-UNet |
| `sam2video`, `sam3video` | volumetric | SAM 2.1 and SAM 3 video predictors, slices as frames |
| `medsam2` | volumetric | MedSAM2 |
| `sammed3d`, `segvol`, `vista3d` | volumetric | SAM-Med3D (turbo), SegVol, VISTA3D |
| `usam2_t`, `usam2_l`, `usam2_s_em_mito`, `usam2_s_em_nuclei` | volumetric | µSAM2: general-purpose models `hvit_t_cells` and `hvit_l_cells`, EM organelle models |
| `nninteractive`, `nninteractive_3dbbox`, `nninteractive_v1` | volumetric | nnInteractive v2.0, its 3D-box variant, and v1.0 |

Prompts, refinement and timing per model: [`src/interbench/models/README.md`](src/interbench/models/README.md).

**Adding a model.** Subclass `InteractiveModel` in `src/interbench/models/<name>.py` (`name`, `dim`,
`supported_prompt_types`, `_load_model`, `set_image`, `predict`) and decorate it with `@register_model`. Add the
module to `_MODEL_MODULES` and its weights to `CHECKPOINT_REGISTRY` in `registry.py`, and its dependencies as an extra
in `pyproject.toml`. `predict` receives the accumulated prompt in canonical voxel space and returns
`(binary mask, logits or None)`.

**Adding a strategy.** Subclass `PromptStrategy` (static) or one of the `InteractivePromptStrategy` bases in
`src/interbench/strategies/`, decorate it with `@register_static_strategy` or `@register_interactive_strategy`, and
import its module in `strategies/__init__.py`.

## Reproducing the nnInteractive paper

[`paper/nninteractive/`](paper/nninteractive/README.md) holds every interbench run behind the paper (as recipes), the
result tables, the analysis and figure code, and the four test sets we built for the comparison with µSAM2.
`python paper/nninteractive/reproduce.py` rebuilds the paper's benchmark figures, tables and statistics from the
published results in about 20 seconds.

## Tests

`tests/regression` checks that a change does not alter any result: the prompts of every strategy, the run, evaluate
and pool pipeline, the predictions of every model wrapper (on a GPU), and the paper's figures and tables. See
[`tests/regression/README.md`](tests/regression/README.md).

```bash
pytest tests/regression
```

## Citation

If you use interbench, please cite:

```bibtex
@article{isensee2026nninteractive,
  title   = {nnInteractive: universal 3D segmentation from intuitive 2D prompts},
  author  = {Isensee, Fabian and Rokuss, Maximilian and Kr{\"a}mer, Lars and Hamm, Benjamin and Dreher, Kris K. and
             Dinkelacker, Stefan and Langenberg, Moritz and {Ulrich Harsy}, Constantin and Deissler, Jonathan and
             Kirchhoff, Yannick and Gotkowski, Karol and Koslov, Dimitri and Cho, Jaeyoung and Vollmuth, Philipp and
             Floca, Ralf and Maier-Hein, Klaus H.},
  journal = {arXiv preprint arXiv:2503.08373},
  year    = {2026}
}
```

## License

interbench is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The benchmarked methods are not part of this
repository. Their code is installed from their packages or fetched from their official repositories, and their
weights are downloaded from the official releases, each under its own license ([THIRD_PARTY.md](THIRD_PARTY.md)).
The labels of the test sets in `paper/nninteractive/datasets/` are not covered by the Apache License: the labels of
Dataset440 and Dataset442 are CC0, like their sources, and our annotations of Dataset447 are CC BY 4.0 (see the README
of each dataset).

## Acknowledgements

interbench is developed and maintained by the Division of Medical Image Computing at the German Cancer Research Center
(DKFZ) and Helmholtz Imaging.
