# interbench

interbench is a framework for benchmarking interactive 3D segmentation methods under the same conditions. It simulates
the prompts of a user (points, boxes, lassos, scribbles) from the ground truth, runs every method on the same images
with the same prompts, refines over a fixed number of correction steps, measures each method's inference time the same
way, and evaluates and aggregates the results.

It was used for the benchmark of the nnInteractive paper; everything needed to reproduce the paper's
figures and tables is in [`paper/nninteractive/`](paper/nninteractive/README.md).

## What makes the comparison fair

- **Same inputs.** Every method gets the images as they are (no per-method cropping or tiling) and does its own
  preprocessing, as in its official inference code. The wrappers follow the official releases; deviations and benchmark
  choices are documented per model in [`src/interbench/models/README.md`](src/interbench/models/README.md).
- **Same prompts.** Prompts are simulated deterministically from the ground truth. The seed of every object is derived
  from the run seed, dataset, strategy, case and label, so all methods get identical prompts for the same strategy,
  independent of which other cases or methods run.
- **Same interaction budget.** Interactive strategies start with one prompt and add one correction per step, placed on
  the largest error of the previous prediction (10 steps in the paper). 2D methods get one prompt per slice of the
  object, which is counted as such.
- **Same timing.** Each `predict` call is timed with CUDA synchronisation, after a short idle pause and with the
  prediction export paused. What falls into the timed call differs by model and is listed per model.
- **Same aggregation.** Dice per object, averaged over the objects of each image, then over the images of a dataset,
  then over datasets.

## Installation

```bash
git clone https://github.com/MIC-DKFZ/interbench.git && cd interbench
pip install -e .                          # core
pip install -e ".[sam,nninteractive]"     # the dependencies of the models you run
pip install -e ".[all,test]"              # everything
interbench fetch-upstream                 # official code of MedSAM, MedSAM2, SAM-Med2D, SAM-Med3D, SegVol, VISTA3D
```

Some methods are not installable packages; `interbench fetch-upstream` clones their official repositories at pinned
commits into `$INTERBENCH_UPSTREAM` (default `~/.cache/interbench/upstream`), see
[`src/interbench/models/upstream.py`](src/interbench/models/upstream.py). µSAM2 additionally needs
`pip install --no-deps micro_sam==2.0.1` (see the models README).

Three environment variables are required:

```bash
export INTERBENCH_DATA=/path/to/datasets       # nnU-Net style datasets (below)
export INTERBENCH_MODELS=/path/to/checkpoints  # model weights, names in src/interbench/models/registry.py
export INTERBENCH_RESULTS=/path/to/results     # outputs
```

Model weights are not distributed with interbench; download them from the official releases. Their licenses and
terms of use apply.

## Datasets

Datasets follow the nnU-Net layout below `$INTERBENCH_DATA`:

```text
Dataset140_Name/
├── dataset.json                 # labels, channel_names (the modality, e.g. "CT")
├── dataset_interbench.json      # optional: label groups, e.g. {"labels": {"nodule": [4, 5]}}
├── imagesTr/case001_0000.nii.gz
└── labelsTr/case001.nii.gz
```

Every label value is one target object. In `dataset_interbench.json` a label can list several values that are
instances of one class; each instance present in an image is a target. Images and labels are read in canonical
`(Z, Y, X)` voxel space; predictions are written back in the original orientation of the image.

## Running a benchmark

A config lists models, prompt strategies, datasets and seeds; every compatible model and strategy pair runs:

```yaml
seeds: [42]
models: [sam2video, nninteractive]
datasets:
  - identifier: 140
    excluded_labels: [0]
  - identifier: 81
    native_grid: true   # far from clinical scale: models that resample to a fixed spacing keep the voxel grid
prompting:
  prompt_strategies:
    - point__interactive__3d__axial__axial_error__10steps
    - box__static__3d_single_slice__axial
compute_nsd: true      # optional: Normalised Surface Distance per object, in addition to Dice (slower)
nsd_tolerance_mm: 2    # or nsd_tolerance_voxels: 1 for data without a meaningful physical spacing
```

```bash
interbench run -c config.yaml [--datasets 140] [--part 0 --nparts 4]   # inference; --part/--nparts shard the cases
interbench evaluate -c config.yaml --workers 8                         # Dice (and optionally NSD) per object
interbench pool --results-dir $INTERBENCH_RESULTS                       # summary tables
interbench objects --results-dir $INTERBENCH_RESULTS --out objects.csv.gz   # per-object results as one table
interbench plot --summaries $INTERBENCH_RESULTS --out plots/              # refinement curves, Dice vs time, static Dice, AUC
```

`run` skips objects whose predictions exist, so interrupted jobs can simply be started again.

### Many runs and clusters

A recipe file names dataset groups and lists which models and strategies run on them (see
[`src/interbench/jobs.py`](src/interbench/jobs.py) and the paper's
[`recipes.yaml`](paper/nninteractive/recipes.yaml)). `interbench jobs` turns it into one config per model and strategy
and one `interbench run` command per model, strategy and dataset:

```bash
interbench jobs --recipes recipes.yaml --out jobs/ --results-dir $INTERBENCH_RESULTS [--parts parts.yaml]
interbench jobs --recipes recipes.yaml --out jobs/ --profile my_cluster.yaml   # also writes jobs/submit.sh
interbench pool --results-dir $INTERBENCH_RESULTS --recipes recipes.yaml --select main --output-dir summaries/main
```

`jobs.txt` holds plain commands for any scheduler. A cluster profile wraps them for a scheduler;
[`examples/cluster_profiles/lsf_example.yaml`](examples/cluster_profiles/lsf_example.yaml) is a blueprint for LSF. Runs
whose inference times are compared (`timed: true` in a recipe) should each have a GPU to themselves, and all methods
should be timed on the same GPU type.

## Results

```text
$INTERBENCH_RESULTS/{model}/Dataset{NNN}/{strategy}/seed{N}/[iter_{k}/]
    {case}_label{L}_pred.nii.gz     prediction
    {case}_label{L}_prompt.json     the (accumulated) prompt
    {case}_label{L}_meta.json       case, label, seed, set_image_time_s, predict_time_s
    results.json                    per object: Dice, extent in slices (n_x, n_y, n_z), times   (evaluate)
    results_summary.json            per dataset: means over cases and over objects              (evaluate)
```

Interactive strategies write `iter_0` (initial prompt) to `iter_{n}`. `pool` writes `summary.csv`, `dice_summary.csv`
and `time_summary.csv` (static strategies) and `dice_summary_interactive[_dense].csv` /
`time_summary_interactive[_dense].csv` (interactive strategies, per dataset and averaged over datasets, with the area
under the refinement curve).

## Models and strategies

| Model | Dim | Method |
|---|---|---|
| `sam`, `sam2`, `sam3` | 2D | Segment Anything 1, 2.1, 3 (tracker head) |
| `medsam`, `sammed2d`, `scribbleprompt` | 2D | MedSAM, SAM-Med2D, ScribblePrompt-UNet |
| `sam2video`, `sam3video`, `medsam2` | 3D | SAM 2.1 / SAM 3 video predictors on slices, MedSAM2 |
| `sammed3d`, `segvol`, `vista3d` | 3D | SAM-Med3D (turbo), SegVol, VISTA3D |
| `usam2_t`, `usam2_l`, `usam2_s_em_mito`, `usam2_s_em_nuclei` | 3D | µSAM2 (Segment Anything for Microscopy 2) |
| `nninteractive`, `nninteractive_3dbbox`, `nninteractive_v1` | 3D | nnInteractive |

Prompts, refinement and timing per model: [`src/interbench/models/README.md`](src/interbench/models/README.md).
Prompt strategies and their naming scheme: [`src/interbench/strategies/ReadMe.md`](src/interbench/strategies/ReadMe.md);
`python scripts/print_interaction_options.py` lists all registered strategies.

**Adding a model:** subclass `InteractiveModel` in `src/interbench/models/<name>.py` (`name`, `dim`,
`supported_prompt_types`, `_load_model`, `set_image`, `predict`), decorate it with `@register_model`, add the module to
`_MODEL_MODULES` and its weights to `CHECKPOINT_REGISTRY` in `registry.py`, and an extra in `pyproject.toml`. `predict`
receives the accumulated prompt in canonical voxel space and returns `(binary mask, logits or None)`.

**Adding a strategy:** subclass `PromptStrategy` (static) or an `InteractivePromptStrategy` base in
`src/interbench/strategies/`, decorate it with `@register_static_strategy` / `@register_interactive_strategy` and
import the module in `strategies/__init__.py`.

## Tests

`tests/regression` checks that a change does not alter any result: the prompts of every strategy, the
run / evaluate / pool pipeline, every model wrapper's predictions (on a GPU) and the paper's figures and tables. See
[`tests/regression/README.md`](tests/regression/README.md).

```bash
pytest tests/regression
```

## License

interbench is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The benchmarked methods are not part of this
repository: their code is installed from their packages or fetched from their official repositories, and their
weights are downloaded from the official releases, each under its own license ([THIRD_PARTY.md](THIRD_PARTY.md)).
