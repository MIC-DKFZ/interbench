# Datasets we built for the µSAM2 comparison

Four test sets of the paper's µSAM2 comparison are not available as such from their sources: we rescaled them to the
scale µSAM2's own evaluation uses, cut tiles or crops, selected targets, or annotated them ourselves. Each folder here
describes how, holds what is ours to share, and comes with a script that downloads the images (and, where needed, the
labels) from the public sources and writes the dataset exactly as we benchmarked it, checked against our checksums:

```bash
python paper/nninteractive/datasets/build_dataset447.py --out $INTERBENCH_DATA
```

| Dataset | Content | In this folder | Download | Extra packages |
|---|---|---|---|---|
| [440](Dataset440_AIVE_HeLa_nuclei_26nm/README.md) | HeLa nuclei, FIB-SEM (EMPIAR-12885) at 26 nm | labels (CC0) | ~5 GB | - |
| [441](Dataset441_EtchACell_HeLa_nuclei_40nm/README.md) | HeLa nuclei, SBF-SEM (EMPIAR-10478, S-BSST448) at 40 nm | checksums only; labels rebuilt from the source | ~17 GB | - |
| [442](Dataset442_Xing_human_liver_nuclei_32nm/README.md) | hepatocyte nuclei, SBF-SEM (EMPIAR-13356) at 32 nm | labels (CC0), crop coordinates | ~48 GB | `tifffile imagecodecs` |
| [447](Dataset447_MacrophageA431_mito_manual/README.md) | mitochondria in a macrophage, FIB-SEM (EMPIAR-13420), manual annotations | labels (CC BY 4.0), tile coordinates | ~3 GB | - |

Downloads resume where they stopped and go to `$INTERBENCH_DATA/.downloads` (delete it afterwards). The other test
sets are used as published by their sources; see the paper for sources, licenses and access.
