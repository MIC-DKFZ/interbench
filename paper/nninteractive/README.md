# The nnInteractive paper: benchmark results, figures and tables

This folder rebuilds every figure, table and statistic of the nnInteractive paper
([arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)) that comes from the interbench benchmark, from the published
results. It also lists every benchmark run behind them, so the runs can be repeated.

| Path | Contents |
|---|---|
| `recipes.yaml` | every interbench run behind the paper (models, prompt strategies, datasets), in five recipes |
| `datasets.tsv` | the 31 evaluation datasets (Supplementary Table 3): name, modality, target, images, objects |
| `microscopy_datasets.tsv` | the 19 µSAM2 test sets (Supplementary Table 10): name, structure, imaging, images, objects |
| `results/summaries/<recipe>/` | `interbench pool` output of each recipe's runs (per dataset and averaged over datasets) |
| `results/objects_137_139.csv.gz` | per-object results of Dataset137 and Dataset139 (`interbench objects`) |
| `results/microscopy_objects.tsv.gz` | per-object Dice of the µSAM2 comparison (`interbench objects`) |
| `analysis/` | merging of the two datasets that share their images, the µSAM2 comparison, statistics, Supplementary Data 1, Supplementary Table 4 |
| `figures/` | the figure code |
| `datasets/` | the four µSAM2 test sets we built ourselves: labels where we may share them, and a builder script per set |
| `reproduce.py` | runs everything above |

## Rebuilding the figures and tables

```bash
pip install -e ".[test]"            # pandas, matplotlib, scipy, openpyxl
python paper/nninteractive/reproduce.py [--out DIR]
```

The figures are set in the [Urbanist](https://fonts.google.com/specimen/Urbanist) font, and the figure code stops if it
is missing. Install it from Google Fonts into your user font folder (for example `~/.local/share/fonts` on Linux) and
delete matplotlib's font cache (`rm -r ~/.cache/matplotlib`) before the first run.

`reproduce.py` takes about 20 seconds and writes to `paper/nninteractive/output/`:

1. `merged/`: Dataset137 (HCC-TACE-Seg, liver) and Dataset139 (HCC-TACE-Seg, tumours) are the same 65 scans with
   different targets. They run as two datasets and count as one in every aggregate: Dice per object, averaged over the
   objects of each image of both datasets, then over the images (`analysis/merge_shared_image_datasets.py`).
2. `analysis/`: the µSAM2 comparison on its 19 test sets, per case (`analysis/microscopy_per_case.py`), with
   `microscopy_note4.txt`, the paired-point run and the recovery of poorly started objects quoted in Supplementary
   Note 4.
3. `figures/`: one folder per figure with PNG, PDF and the tables the panels were drawn from (Figs. 3 and 4 and
   Supplementary Figs. 3 to 5 also as SVG).
4. `statistics.txt` (paired Wilcoxon signed-rank tests with Holm correction for Fig. 3a-c, `analysis/statistics.py`),
   `Supplementary_Data_1.xlsx` (`analysis/supplementary_data_1.py`) and `refinement_auc_table.{csv,tex}`
   (Supplementary Table 4, `analysis/refinement_auc_table.py`).

| Output folder | Paper | Content |
|---|---|---|
| `Fig3_benchmark` | Fig. 3 | single point and single box per dataset, point refinement, nnInteractive's prompt types |
| `Fig4_annotation_time` | Fig. 4 | Dice against estimated annotation time (1 s per interaction plus measured inference time) |
| `SuppFig1_by_image_type` | Suppl. Fig. 1 | point refinement by image type |
| `SuppFig3_interactions_inference_time` | Suppl. Fig. 3 | the refinement curves against interactions and against inference time |
| `SuppFig4_interaction_time_sensitivity` | Suppl. Fig. 4 | Fig. 4 at other times per interaction |
| `SuppFig5_point_schemes` | Suppl. Fig. 5 | the four point sampling schemes of the volumetric methods |
| `SuppFig9_musam2` | Suppl. Fig. 9 | comparison with µSAM2 on its test sets |
| `SuppFig10_prerelease` | Suppl. Fig. 10 | released and pre-release nnInteractive |

`tests/regression/test_paper_figures.py` runs `reproduce.py` and compares every output with the files of the paper:
every figure data table and the statistics byte for byte, every cell of Supplementary Data 1, and the PNGs when the
installed matplotlib is 3.10.5 (other versions draw slightly different pixels).

Not built here, because they do not come from the benchmark: Figs. 1, 2 and 5, Supplementary Figs. 2 and 6 to 8
(example prompts and resource measurements), and the normalized surface distance results of Supplementary Note 5 and
Supplementary Figs. 11 and 12.

## Rerunning the benchmark

```bash
interbench jobs --recipes paper/nninteractive/recipes.yaml --out jobs/ --results-dir $INTERBENCH_RESULTS
# run the commands in jobs/jobs.txt (or jobs/submit.sh with a cluster profile, see the main README), then
interbench evaluate --results-dir $INTERBENCH_RESULTS --workers 8
for r in main iteration_types point_sampling prerelease; do
  interbench pool --results-dir $INTERBENCH_RESULTS --recipes paper/nninteractive/recipes.yaml --select $r \
      --output-dir paper/nninteractive/results/summaries/$r --overwrite
done
interbench objects --results-dir $INTERBENCH_RESULTS --datasets 137 139 --out paper/nninteractive/results/objects_137_139.csv.gz
interbench objects --results-dir $INTERBENCH_RESULTS \
    --datasets 355 360 361 362 365 366 371 378 381 386 399 410 411 428 429 440 441 442 447 \
    --models nninteractive nninteractive_v1 usam2_t usam2_l usam2_s_em_mito usam2_s_em_nuclei \
    --out microscopy_objects.tsv.gz   # the published table keeps the microscopy recipe's strategies; extra columns are ignored
```

- **Datasets.** The runs need the datasets in the nnU-Net layout below `$INTERBENCH_DATA`, as they were benchmarked.
  Their sources are given in Supplementary Tables 3 and 10, and their licences and access conditions are those of each
  source. The benchmark evaluates instances: lesion classes were split into connected components (for example one
  target per liver tumour in HCC-TACE-Seg), and organ targets include the lesions inside them (the liver as the union
  of the liver and tumour labels), so organs and lesions are separate datasets with the same images (Dataset137 and
  Dataset139). Datasets with many objects were reduced to a random subset of objects (Supplementary Tables 3 and 10).
  This conversion is not part of interbench. Only the four
  µSAM2 test sets we built ourselves (440, 441 and 442 at µSAM2's evaluation scale, 447 with our manual annotations)
  can be rebuilt with the scripts in [`datasets/`](datasets/README.md).
- **Settings.** Seed 42 and 10 correction steps. One axial point scheme for all volumetric methods (SegVol with
  positive corrections only) and the slice-wise axial scheme for the 2D methods. The boxes and other schemes are listed
  in `recipes.yaml` and in `src/interbench/models/README.md`. On datasets far from clinical scale (`native_grid` in
  `recipes.yaml`), SAM-Med3D and VISTA3D, which otherwise resample every image to 1.5 mm, run on the native voxel
  grid. All other methods always do.
- **Timing.** The point runs of the `main` recipe are the timed runs of Fig. 4. Each of them had an NVIDIA L40S GPU to
  itself, and the inference time is the model's `predict` time per step (what it includes per method is listed in
  `src/interbench/models/README.md`). The µSAM2 `hvit_l_cells` point runs on 291, 355, 362 and 399 are an exception:
  they ran on shared GPUs, so their times in `results/summaries/main` are not comparable, and no figure or table uses
  them.
- **Software.** nnInteractive 2.7.1 with the released model (`nnInteractive_v2.0`, model `nninteractive`) and the
  pre-release model published with the preprint (`nnInteractive_v1.0`, model `nninteractive_v1`), PyTorch 2.15 and
  micro_sam 2.0.1. Results on other GPUs or software versions can differ slightly. The model wrappers' predictions
  are checked against the code of the final runs by `tests/regression/test_models_gpu.py`.
