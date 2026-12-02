# Dataset447: mitochondria in a human macrophage (FIB-SEM), manual annotations

The EM mitochondria test set of the paper's µSAM2 comparison: 35 manually annotated mitochondria in 14 tiles of a
FIB-SEM volume. This folder holds the annotations and the tile coordinates; the images are downloaded from EMPIAR:

```bash
python paper/nninteractive/datasets/build_dataset447.py --out $INTERBENCH_DATA
```

writes `$INTERBENCH_DATA/Dataset447_MacrophageA431_mito_manual` (images, labels, `dataset.json`), ready for
`interbench run`. It downloads the 2,123 source slices the tiles need (about 3 GB, resumable; delete
`$INTERBENCH_DATA/.downloads` afterwards) and checks every image tile against the checksum of the one we benchmarked.

## Source

EMPIAR-13420, image set `data/FIB/240801_HumanMP_Control`: FIB-SEM of a primary human macrophage grown in control
differentiation medium, 2888 aligned slices of 1054 x 5408 px, uint8, 6 x 6 x 12 nm (x, y, z).

- Szkalisity Á, Vanharanta L, Saito H, Vörös C, Li S, Isomäki A, Tomberg T, Strachan C, Belevich I, Jokitalo E,
  Ikonen E (2025). Nuclear envelope-associated lipid droplets are enriched in cholesteryl esters and increase during
  inflammatory signaling. The EMBO Journal 44(10):2774-2802. https://doi.org/10.1038/s44318-025-00423-2
- Belevich I, Szkalisity A, Vanharanta L, Ikonen E, Jokitalo E (2026). SBF-SEM and FIB-SEM datasets and models of
  human macrophage and A431 cells. EMPIAR-13420. https://doi.org/10.6019/EMPIAR-13420

This volume is also µSAM2's test set `macrophage_a431_mito`. Its labels there are the connected components of the
depositors' automatic semantic mitochondria segmentation; in this cell the mitochondria form networks, so many of those
objects are several touching mitochondria merged into one. We therefore annotated mitochondria by hand.

## Annotations

We tiled the image because it was too large; we randomly selected tiles and randomly selected mitochondria which we
then annotated manually (Fabian Isensee).

- Tiles: the volume in z blocks of 212-213 slices, each split into two halves in x that follow the cell; in y each
  tile ends 64 px below the lowest structure labelled by the depositors.
- 35 mitochondria in 14 tiles, one label value per mitochondrion (1..k per tile). One selected tile ended up without
  an annotation and is left out.
- Annotation specks smaller than 100 voxels (1-8 voxels) were removed, so every label is one 26-connected component.
  Mitochondria cut by a tile face are targets like all others.

## Files

| File | Content |
|---|---|
| `tiles.tsv` | per tile: case name, source image set and slice files, voxel range in the source volume (`z0 z1 y0 y1 x0 x1`, zero-based, stop exclusive), number of annotated mitochondria, label file, MD5 of the image tile (uint8 array, z-y-x order) |
| `labelsTr/<case>.nii.gz` | the annotations of a tile, same geometry as its image (spacing 6 x 6 x 12 nm, origin 0, identity direction) |
| `dataset.json`, `dataset_interbench.json` | nnU-Net dataset description; the interbench version groups the label values into one class, so every annotated mitochondrion is a target |

## License

Images: EMPIAR-13420 states no license of its own; per EMPIAR's policy (https://www.ebi.ac.uk/empiar/policies/) all
EMPIAR data are available under CC0. They are not redistributed here. Annotations in this folder: CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/); please cite the paper and the sources above when you use them.
