# Dataset441: HeLa nuclei in SBF-SEM at 40 nm (Etch a Cell)

An EM nucleus test set of the paper's µSAM2 comparison: 18 nuclei, one per region of interest (ROI), at the scale
µSAM2's own evaluation uses for this data (`etchacell_nucleus`: 10 nm pixels downsampled 4x, 50 nm sections). Images
and labels are both rebuilt from their public sources; the labels are not redistributed here (their licence is not
stated, see below):

```bash
python paper/nninteractive/datasets/build_dataset441.py --out $INTERBENCH_DATA
```

writes `$INTERBENCH_DATA/Dataset441_EtchACell_HeLa_nuclei_40nm` (images, labels, `dataset.json`), ready for
`interbench run`. It downloads the 18 ROI stacks (about 17 GB, uncompressed TIFF) and the label archive (28 MB),
resumable (delete `$INTERBENCH_DATA/.downloads` afterwards), and checks every image and label against the checksums of
the dataset we benchmarked (`cases.tsv`). It needs about 8 GB of memory.

## Sources

- Images: EMPIAR-10478, the 18 cropped ROIs of the HeLa SBF-SEM benchmark volume (EMPIAR-10094), uncompressed TIFF
  stacks, uint8, 10 x 10 x 50 nm (x, y, z). Each ROI is 2000 x 2000 px (smaller at the edge of the full volume) and up
  to 300 slices around one cell.
- Labels: BioStudies S-BSST448, `Aggregations.zip`: per ROI the nuclear envelope of the central cell, traced by Etch a
  Cell citizen-science volunteers and aggregated into a consensus. Only the nucleus of the central cell is traced; the
  other nuclei in the field of view are not labelled.

Citations:

- Spiers H, Songhurst H, Nightingale L, de Folter J, Zooniverse Volunteer Community, Hutchings R, Peddie CJ, Weston A,
  Strange A, Hindmarsh S, Lintott C, Collinson LM, Jones ML (2021). Deep learning for automatic segmentation of the
  nuclear envelope in electron microscopy data, trained with volunteer segmentations. Traffic 22(7):240-253.
  https://doi.org/10.1111/tra.12789
- Peddie CP, Jones ML, Collinson LM (2020). Cropped regions from Serial Block Face SEM of HeLa cell pellet with 10 nm
  pixels and 50 nm slices (benchmark dataset). EMPIAR-10478. https://doi.org/10.6019/EMPIAR-10478

## What the builder does

Per ROI (case `etchacell_<ROI>`):

1. **Nucleus from the envelope**, as in µSAM2's evaluation data: the envelope (trace > 0) is closed per slice with a
   disk of radius 5 and filled per slice and in 3D.
2. **Crop in z to the traced slices** (`z0`, `z1` in `cases.tsv`, zero-based, stop exclusive). The envelope is traced
   only on a contiguous range of slices; in several ROIs the nucleus continues beyond it without labels, which would
   count as background. In four ROIs the last traced slices at one end carry clearly wrong consensus labels and are
   left out as well (found by comparing each slice's filled mask with its neighbours, then checked by eye):
   - ROI_2832-1692-1 z 0-4: in z 4 a stray line runs from the envelope to the image border, so the fill fails;
   - ROI_3624-2712-201 z 5-7: z 6 is a large blob over the cytoplasm, z 7 has an extra hook;
   - ROI_1416-1932-171 z 281-282 and ROI_3588-3972-1 z 102: the last slices jump to a much larger region that includes
     cytoplasm.
   y and x stay whole.
3. **Target**: the 26-connected components of at least 100 voxels, one nucleus per ROI (the closing leaves a few specks
   of 1-2 voxels in two ROIs, which are dropped).
4. **40 nm in-plane**: y and x cropped to a multiple of 4 (at most 3 px dropped at the high end), image = mean of each
   1 x 4 x 4 block rounded to uint8, label = nucleus where at least half of the block is nucleus. Spacing
   (40, 40, 50) nm, origin at the centre of the first block.

## Files

| File | Content |
|---|---|
| `cases.tsv` | per case: ROI, source file in EMPIAR-10478, ROI shape, traced slices (`traced_z0`, `traced_z1`), the z crop (`z0`, `z1`), the shape at 40 nm and the MD5 of the image and label arrays (uint8, z-y-x order) |
| `dataset.json`, `dataset_interbench.json` | nnU-Net dataset description; label 1 = the nucleus of the central cell |

## License

Images: EMPIAR-10478 states no license of its own; per EMPIAR's policy (https://www.ebi.ac.uk/empiar/policies/) all
EMPIAR data are available under CC0. Labels: BioStudies S-BSST448 states no license, so they are not redistributed
here; the builder downloads them from the source. Please cite the sources above when you use the data.
