# Dataset442: hepatocyte nuclei in human liver (SBF-SEM) at 32 nm

One of the EM nucleus test sets of the paper's µSAM2 comparison: 6 nuclei in 3 crops of 256 x 1024 x 1024 voxels at
32 x 32 x 55 nm, the scale µSAM2's own evaluation uses for this data. This folder holds the labels and the crop
coordinates; the images are downloaded from EMPIAR:

```bash
pip install tifffile imagecodecs
python paper/nninteractive/datasets/build_dataset442.py --out $INTERBENCH_DATA
```

writes `$INTERBENCH_DATA/Dataset442_Xing_human_liver_nuclei_32nm` (images, labels, `dataset.json`), ready for
`interbench run`. The source sections are 20000 x 20000 px each, so the script fetches only the rows the crops need with
HTTP range requests, but that is still about 48 GB and can take a day, depending on EMPIAR's speed. It is resumable
(finished row chunks are kept, reduced to 32 nm, in `$INTERBENCH_DATA/.downloads`, about 1.5 GB; delete it afterwards)
and checks every image crop against the checksum of the one we benchmarked.

## Source

EMPIAR-13356: SBF-SEM of human periportal liver, 597 sections of 20000 x 20000 px, uint16, 8 nm pixels, ~55 nm sections,
with the authors' automatic segmentations (nnU-Net, predicted at 16 nm) as one binary mask per class and section. Nuclei
and organelles are labelled only in the hepatocyte region.

- Xing C, et al. Multiscale volume electron microscopy of the human liver maps vascular-cellular architecture,
  organelle dynamics and inter-organelle communication. bioRxiv (2026). https://doi.org/10.64898/2026.04.22.719970
- EMPIAR-13356: https://www.ebi.ac.uk/empiar/EMPIAR-13356/

## What we did

- **Scale.** 8 nm pixels reduced 4x in x and y to 32 nm, sections unchanged: image by the mean of each 4 x 4 block
  (rounded), masks by block majority (a voxel is set if at least 8 of its 16 pixels are).
- **Crops.** The whole volume is far too large for one test case (about 15 billion voxels even at 32 nm), so we cut
  crops of 256 x 1024 x 1024 voxels (14.1 x 32.8 x 32.8 µm; a hepatocyte nucleus is 11-16 µm wide). They were chosen
  from the masks alone, without looking at images or model results: from section 206 on (the nucleus mask of section
  205 is broken in the source), one band of rows with non-overlapping windows along x that hold the most nuclei lying
  at least 90 % inside the window and inside the hepatocyte mask. µSAM2's evaluation uses boxes of only 32 sections,
  thinner than a nucleus; ours keep most nuclei whole in z.
- **Targets.** In each crop the 26-connected components of the nucleus mask with at least 625 voxels (10,000 voxels at
  8 nm) and at least 90 % of their voxels in the hepatocyte mask, one label value each. No label where the image is
  empty (at the edge of the imaged tissue the source mask spills into the empty margin).
- **Quality check.** Every target was then inspected visually (Fabian Isensee); 6 of 11 were kept. Removed: one
  nucleus whose mask the source segmentation cuts off abruptly, one nucleus cap cut by the crop's first section, and
  three nuclei pressed hard against the crop border. A fourth crop was left without a target and dropped.

The labels are therefore the source's automatic segmentation, reduced to 32 nm; they were not proofread or edited.

## Files

| File | Content |
|---|---|
| `cases.tsv` | per crop: case name, source sections `z0 z1` and 8 nm rows `y0 y1` and columns `x0 x1` (zero-based, stop exclusive; the section number is the number in the source file name), number of targets, label file, MD5 of the image crop (uint16 array, z-y-x order) |
| `labelsTr/<case>.nii.gz` | the nuclei of a crop, one label value each; spacing 32 x 32 x 55 nm, origin at the centre of the first 4 x 4 block in source coordinates (nm), identity direction |
| `dataset.json`, `dataset_interbench.json` | nnU-Net dataset description; the interbench version groups the label values into one class, so every nucleus is a target |

## License

EMPIAR-13356 states no license of its own; per EMPIAR's policy (https://www.ebi.ac.uk/empiar/policies/) all EMPIAR data
are available under CC0. The images are not redistributed here. The labels in this folder are derived from the
source's nucleus masks and are, like them, CC0.
