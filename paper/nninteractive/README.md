# nnInteractive: benchmark results, figures and tables

Everything needed to rebuild the interbench-based figures, tables and statistics of the paper, and to rerun the
benchmark that produced them.

| Path | Contents |
|---|---|
| `recipes.yaml` | every interbench run behind the paper (models, prompt strategies, datasets), in five recipes |
| `datasets.tsv` | the 31 evaluation datasets: name, modality, target, images, objects |
| `results/summaries/<recipe>/` | `interbench pool` output of each recipe's runs (per-dataset and averaged tables) |
| `results/objects_137_139.csv.gz` | per-object results of Dataset137 and Dataset139 (`interbench objects`) |
| `results/microscopy_objects.tsv.gz` | per-object Dice of the µSAM2 comparison (`interbench objects`) |
| `analysis/` | merge of datasets that share their images, µSAM2 comparison tables, statistics, Supplementary Data 1 |
| `figures/` | the figure code (`main.py`: main and supplementary figures; `supplementary_figures.py`: three more) |
| `reproduce.py` | runs all of the above |

## Rebuilding the figures and tables

```bash
pip install -e ".[test]"            # pandas, matplotlib, scipy, openpyxl
python paper/nninteractive/reproduce.py [--out DIR]
```

It takes about 20 s and writes to `paper/nninteractive/output/`:

1. `merged/`: Dataset137 (HCC-TACE-Seg, liver) and Dataset139 (HCC-TACE-Seg, tumours) are the same 65 scans with
   different targets. They run as two datasets and count as one in every aggregate: Dice per object, averaged over
   the objects of each image of both datasets, then over the images (`analysis/merge_shared_image_datasets.py`).
2. `analysis/`: the µSAM2 comparison on its 21 test sets, per case (`analysis/microscopy_per_case.py`; 416 and 433 are
   the same volumes with different targets and are pooled per image where all datasets are summarised).
3. `figures/`: one folder per figure with PNG, PDF, SVG and the tables the panels were drawn from.
4. `statistics.txt` (paired Wilcoxon signed-rank tests with Holm correction for Fig. 3a-c, `analysis/statistics.py`),
   `Supplementary_Data_1.xlsx` (`analysis/supplementary_data_1.py`) and `refinement_auc_table.{csv,tex}` (Suppl.
   Table 4, `analysis/refinement_auc_table.py`).

| Output folder | Paper | Content |
|---|---|---|
| `Figure3 - Quantitative Results` | Fig. 3 | single point and single box per dataset, point refinement, nnInteractive's prompt types |
| `Figure4 - Annotation Time` | Fig. 4 | Dice against estimated annotation time (1 s per interaction plus measured inference time) |
| `FigureSup1 - Interaction Count and Inference Time` | supplementary | the refinement curves against interactions and against inference time |
| `FigureSup2 - Interaction Time Sensitivity` | supplementary | Fig. 4 at other times per interaction |
| `FigureSup3 - Point Sampling Strategies` | Suppl. Fig. 8 | the four point sampling schemes of the volumetric methods |
| `FigureSup4 - Quantitative Results CT Datasets` | supplementary | Fig. 3a-c on the human CT datasets |
| `TableSup1 - Method Overview` | supplementary | prompt types each method supports |
| `SuppFig1_by_image_type` | Suppl. Fig. 1 | point refinement by image type |
| `SuppFig9_musam2` | Suppl. Fig. 9 | comparison with µSAM2 on its test sets |
| `SuppFig10_prerelease` | Suppl. Fig. 10 | released and pre-release nnInteractive |

`tests/regression/test_paper_figures.py` runs `reproduce.py` and compares the outputs with the files used in the paper:
every figure data table and the statistics byte for byte, every cell of Supplementary Data 1, and the PNGs when the
installed matplotlib is 3.10.5 (other versions draw slightly different pixels). The figures use the Urbanist font.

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
interbench objects --results-dir $INTERBENCH_RESULTS --datasets 355 360 361 362 365 366 371 378 381 384 386 399 410 411 416 418 426 427 428 429 433 \
    --out microscopy_objects.tsv.gz   # then keep the microscopy recipe's strategies and the columns of the published table
```

- **Settings.** Seed 42; 10 correction steps; one axial point scheme for all volumetric methods (SegVol with positive
  corrections only), the slice-wise axial scheme for the 2D methods; the boxes and other schemes as listed in
  `recipes.yaml` and in `src/interbench/models/README.md`. Datasets of non-clinical scale run on their native voxel
  grid (`native_grid` in `recipes.yaml`).
- **Timing.** The point runs of the `main` recipe are the timed runs of Fig. 4. Each of them ran with an NVIDIA L40S GPU
  to itself; the inference time is the model's `predict` time per step (what it includes per method is listed in
  `src/interbench/models/README.md`).
- **Software.** nnInteractive 2.7.1 with the nnInteractive v2.0 checkpoint (`nninteractive_v1`: the v1.0 checkpoint),
  PyTorch 2.15, micro_sam 2.0.1. nnInteractive's prompt-type runs (Fig. 3d) on the evaluation datasets other than
  355, 361, 362, 378, 399, 410 and 435 were made with nnInteractive 2.6.0 and the same checkpoint. Results on other GPUs or software versions can
  differ slightly; the model wrappers' predictions are checked against the code of the final runs by
  `tests/regression/test_models_gpu.py`.
- **Data.** The datasets are listed in `datasets.tsv` (evaluation) and `recipes.yaml` (the µSAM2 test sets); sources,
  licenses and access are given in the paper. Dataset447 (mitochondria in a human macrophage, µSAM2 comparison) has
  labels we annotated by hand; they are in [`datasets/Dataset447_MacrophageA431_mito_manual/`](datasets/Dataset447_MacrophageA431_mito_manual/README.md)
  with the tile coordinates, and `python datasets/build_dataset447.py --out $INTERBENCH_DATA` downloads the images from
  EMPIAR and writes the complete dataset.
