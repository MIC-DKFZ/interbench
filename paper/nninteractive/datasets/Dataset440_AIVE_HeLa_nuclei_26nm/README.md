# Dataset440: HeLa nuclei in FIB-SEM (AIVE), at 26 nm

An EM nucleus test set of the paper's µSAM2 comparison: the nucleus of each of three HeLa FIB-SEM volumes, at the
scale µSAM2's own evaluation uses for this data (30 x 26 x 26 nm). This folder holds the labels; the images are
downloaded from EMPIAR and reduced by the script:

```bash
python paper/nninteractive/datasets/build_dataset440.py --out $INTERBENCH_DATA
```

writes `$INTERBENCH_DATA/Dataset440_AIVE_HeLa_nuclei_26nm` (images, labels, `dataset.json`), ready for `interbench run`.
It downloads the three source volumes (about 5 GB, resumable; delete `$INTERBENCH_DATA/.downloads` afterwards) and
checks every image against the checksum of the one we benchmarked.

## Source

EMPIAR-12885, the overview volumes of datasets 1-3 (HeLa cells): uint8 TIFF stacks of 724 x 720 x 2960,
858 x 806 x 2930 and 618 x 830 x 2948 voxels (z, y, x) at 6.5104 x 6.5104 x 10 nm, with dense organelle class labels
made by the depositors (manual classification in Microscopy Image Browser).

- Padman BS, Lindblom RSJ, Lazarou M (2025). AI-directed voxel extraction and volume EM identify intrusions as sites of
  mitochondrial contact. Journal of Cell Biology 224(10):e202411138. https://doi.org/10.1083/jcb.202411138
- Padman BS, Lindblom R, Lazarou M (2025). Source data for AI-directed voxel extraction and volume EM identify
  intrusions as sites of mitochondrial contact. EMPIAR-12885. https://doi.org/10.6019/EMPIAR-12885

## From the source to this dataset

- Labels: the class ids differ between the three volumes; they were matched by the volumes' class lists. The nucleus is
  the union of the nucleus and chromatin classes (chromatin is labelled as its own class inside the nucleus; µSAM2's
  evaluation merges them the same way). Targets: 26-connected components of the nucleus of at least 10,000 voxels (at
  full resolution), one per volume (in dataset 1 a cap of a nucleus at the volume border).
- Scale: each volume is cropped to a multiple of (3, 4, 4) voxels (z, y, x) and reduced by these factors: image = mean
  of each block, rounded; labels = a voxel takes the label that covers at least half of its block. Spacing
  26.04 x 26.04 x 30 nm, origin at the centre of the first block.
- The muscle volume of the entry (dataset 4) has no nucleus label and is not used.

## Files

| File | Content |
|---|---|
| `cases.tsv` | per case: source file in the EMPIAR entry, source and final shape (z x y x x), MD5 of the final image (uint8 array, z-y-x order), label file, number of targets |
| `labelsTr/<case>.nii.gz` | the target of each case (label 1), same geometry as its image |
| `dataset.json`, `dataset_interbench.json` | nnU-Net dataset description |

## License

EMPIAR-12885 states no license of its own; per EMPIAR's policy (https://www.ebi.ac.uk/empiar/policies/) all EMPIAR
data are available under CC0. The labels in this folder are derived from the depositors' labels and are also CC0;
please cite the sources above when you use them.
