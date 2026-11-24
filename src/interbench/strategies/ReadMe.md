# Model Mapping

Behaviour:
- Slice Selection: Slice with Maximum Foreground
- Point Selection: EDT Center (2D Per Slice or 3D for volume)
- Error Selection: Largest Connected Error Component (2D Per Slice or 3D for volume)
- User Symulation:
  - 3D
  - 2D only Axial
  - 2D All Axes


PreExperiments:
- nninteractive
  - Points Axes
    - point__static__3d__axial
    - point__static__3d__coronal
    - point__static__3d__sagittal
  - Boxes Axes
    - box__static__3d_single_slice__axial
    - box__static__3d_single_slice__coronal
    - box__static__3d_single_slice__sagittal
  - Point Interactive
    - point__interactive__3d__3d__3d_error__nsteps
    - point__interactive__3d__all_axes__all_axes_error__nsteps
    - point__interactive__3d__axial__axial_error__nsteps
  - Box Interactive
    - box__interactive__3d_single_slice__all_axes__3d_error__nsteps
    - box__interactive__3d_single_slice__all_axes__all_axes_error__nsteps
    - box__interactive__3d_single_slice__axial__axial_error__nsteps
    - box_point__interactive__3d_single_slice__all_axes__3d_error__nsteps
    - box_point__interactive__3d_single_slice__all_axes__all_axes_error__nsteps
    - box_point__interactive__3d_single_slice__axial__axial_error__nsteps
  - Box 3D
    - box__static__3d__3d


Fig 2a)
Fig 2b)
Fig 2c

Fig 3a)
Fig 3b)
Fig 3c)
Fig 3d)

### Point (final strategy per model; details and reasons in `../models/README.md`)

sam, sam2, sammed2d, scribbleprompt - point__interactive__2d_slice_wise__axial__axial_error__10steps
sam2video -     point__interactive__3d__all_axes__all_axes_error__10steps
medsam2 -       point__interactive__3d__axial__axial_error__10steps
sammed3d -      point__interactive__3d__3d__3d_error__10steps
segvol -        point__interactive__3d__3d__3d_fn_error__10steps
vista3d -       point__interactive__3d__axial__axial_error__10steps
nninteractive - point__interactive__3d__all_axes__3d_error__10steps

### Box (static, one box per object)
sam, sam2, medsam, sammed2d, scribbleprompt - box__static__2d_per_slice__3d__interpolation_1parts
sam2video -     box__static__3d_single_slice__axial
medsam2 -       box__static__3d_single_slice__axial
nninteractive - box__static__3d_single_slice__all_axes
segvol, nninteractive_3dbbox - box__static__3d__3d

### Box + point (initial box, then point refinement)
sam, sam2, sammed2d, scribbleprompt - box_point__interactive__2d_slice_wise__axial__axial_error__10steps
sam2video -     box_point__interactive__3d_single_slice__axial__all_axes_error__10steps
medsam2 -       box_point__interactive__3d_single_slice__axial__axial_error__10steps
nninteractive - box_point__interactive__3d_single_slice__all_axes__3d_error__10steps
nninteractive_3dbbox - box_point__interactive__3d__3d__3d_error__10steps

## 2D Models

| Model           | Config Name    | Point Scope   | Point Interaction | Box Scope     | Box Interaction |
|-----------------|----------------|---------------|-------------------|---------------|-----------------|
| SAM             | sam            | 2D Per Slice  | Mixed Error       | 2D Per Slice  | Box + Point     |
| SAM2            | sam2           | 2D Per Slice  | Mixed Error       | 2D Per Slice  | Box + Point     |
| MedSam          | medsam         | ---           | ---               | 2D Per Slice  | ---             |
| SamMed 2D       | sammed2d       | 2D Per Slice  | Mixed Error       | 2D Per Slice  | Box + Point     |
| Scribble Prompt | scribbleprompt | 2D Per Slice  | Mixed Error       | 2D Per Slice  | Box + Point     |

## 3D Models

| Model          | Name           | Point Scope | Point Interaction | Box Scope       | Box Interaction  |
|----------------|----------------|-------------|-------------------|-----------------|------------------|
| SAM2 Video     | sam2video      | 3D          | Mixed Error       | 3D Single Slice | Box + Point      |
| MedSam2        | medsam2        | 3D          | FN Error          | 3D Single Slice | Box + Point      |
| Sammed3d       | sammed3d       | 3D          | Mixed Error       | ---             | ---              |
| Segvol         | segvol         | 3D          | FN Error          | 3D              | ---              |
| Vista3D        | vista3d        | 3D          | Mixed Error       | ---             | ---              |
| nnInteractive  | nninteractive  | 3D          | Mixed Error       | 3D Single Slice | Box, Box + Point |

# Static Strategies

`{type}__static__{scope}__{source}`

| Type  | Scope           | Source   | Name                                   |
|-------|-----------------|----------|----------------------------------------|
| Point | 3D              | 3D       | point__static__3d__3d                  |
| Point | 3D              | Axial    | point__static__3d__axial               |
| Point | 3D              | Coronal  | point__static__3d__coronal             |
| Point | 3D              | Sagittal | point__static__3d__sagittal            |
| Point | 3D              | All Axes | point__static__3d__all_axes            |
| Point | 2D Slice Wise   | Axial    | point__static__2d_slice_wise__axial    |
| Box   | 3D              | 3D       | box__static__3d__3d                    |
| Box   | 3D Single Slice | Axial    | box__static__3d_single_slice__axial    |
| Box   | 3D Single Slice | Coronal  | box__static__3d_single_slice__coronal  |
| Box   | 3D Single Slice | Sagittal | box__static__3d_single_slice__sagittal |
| Box   | 3D Single Slice | All Axes | box__static__3d_single_slice__all_axes |
| Box   | 2D Slice Wise   | Axial    | box__static__2d_slice_wise__axial      |
| Lasso    | 3D Single Slice | Axial    | lasso__static__3d_single_slice__axial       |
| Lasso    | 3D Single Slice | Coronal  | lasso__static__3d_single_slice__coronal     |
| Lasso    | 3D Single Slice | Sagittal | lasso__static__3d_single_slice__sagittal    |
| Lasso    | 3D Single Slice | All Axes | lasso__static__3d_single_slice__all_axes    |
| Scribble | 3D Single Slice | Axial    | scribble__static__3d_single_slice__axial    |
| Scribble | 3D Single Slice | Coronal  | scribble__static__3d_single_slice__coronal  |
| Scribble | 3D Single Slice | Sagittal | scribble__static__3d_single_slice__sagittal |
| Scribble | 3D Single Slice | All Axes | scribble__static__3d_single_slice__all_axes |

`lasso` and `scribble` are **image-based** prompts (a 0/1 mask on one axis-aligned
slice) and are only supported by `nnInteractive`.  A lasso is the filled 2D
segmentation of the (error) region on the selected slice; a scribble is the width-2
skeleton (centerline) of that region.

# Interactive Strategies

`{type}__interactive__{scope}__{source}__{error_region}_error__{n}steps`

| Type      | Scope           | Source   | Error Region | Name                                                                         |
|-----------|-----------------|----------|--------------|------------------------------------------------------------------------------|
| Point     | 3D              | 3D       | 3D           | point__interactive__3d__3d__3d_error__nsteps                                 |
| Point     | 3D              | 3D       | 3D FN        | point__interactive__3d__3d__3d_fn_error__nsteps                              |
| Point     | 3D              | All Axes | 3D           | point__interactive__3d__all_axes__3d_error__nsteps                           |
| Point     | 3D              | All Axes | 3D FN        | point__interactive__3d__all_axes__3d_fn_error__nsteps                        |
| Point     | 3D              | Axial    | Axial        | point__interactive__3d__axial__axial_error__nsteps                           |
| Point     | 3D              | Axial    | Axial FN     | point__interactive__3d__axial__axial_fn_error__nsteps                        |
| Point     | 3D              | All Axes | All Axes     | point__interactive__3d__all_axes__all_axes_error__nsteps                     |
| Point     | 3D              | All Axes | All Axes FN  | point__interactive__3d__all_axes__all_axes_fn_error__nsteps                  |
| Point     | 2D Slice Wise   | Axial    | Axial        | point__interactive__2d_slice_wise__axial__axial_error__nsteps                |
| Point     | 2D Slice Wise   | Axial    | Axial FN     | point__interactive__2d_slice_wise__axial__axial_fn_error__nsteps             |
| Box       | 3D              | 3D       | 3D           | box__interactive__3d__3d__3d_error__nsteps                                   |
| Box       | 3D              | 3D       | 3D FN        | box__interactive__3d__3d__3d_fn_error__nsteps                                |
| Box       | 3D Single Slice | All Axes | 3D           | box__interactive__3d_single_slice__all_axes__3d_error__nsteps                |
| Box       | 3D Single Slice | All Axes | 3D FN        | box__interactive__3d_single_slice__all_axes__3d_fn_error__nsteps             |
| Box       | 3D Single Slice | Axial    | Axial        | box__interactive__3d_single_slice__axial__axial_error__nsteps                |
| Box       | 3D Single Slice | Axial    | Axial FN     | box__interactive__3d_single_slice__axial__axial_fn_error__nsteps             |
| Box       | 3D Single Slice | All Axes | All Axes     | box__interactive__3d_single_slice__all_axes__all_axes_error__nsteps          |
| Box       | 3D Single Slice | All Axes | All Axes FN  | box__interactive__3d_single_slice__all_axes__all_axes_fn_error__nsteps       |
| Box       | 2D Slice Wise   | Axial    | Axial        | box__interactive__2d_slice_wise__axial__axial_error__nsteps                  |
| Box       | 2D Slice Wise   | Axial    | Axial FN     | box__interactive__2d_slice_wise__axial__axial_fn_error__nsteps               |
| Box Point | 3D              | 3D       | 3D           | box_point__interactive__3d__3d__3d_error__nsteps                             |
| Box Point | 3D              | 3D       | 3DFN         | box_point__interactive__3d__3d__3d_fn_error__nsteps                          |
| Box Point | 3D Single Slice | All Axes | 3D           | box_point__interactive__3d_single_slice__all_axes__3d_error__nsteps          |
| Box Point | 3D Single Slice | All Axes | 3D FN        | box_point__interactive__3d_single_slice__all_axes__3d_fn_error__nsteps       |
| Box Point | 3D Single Slice | Axial    | Axial        | box_point__interactive__3d_single_slice__axial__axial_error__nsteps          |
| Box Point | 3D Single Slice | Axial    | Axial FN     | box_point__interactive__3d_single_slice__axial__axial_fn_error__nsteps       |
| Box Point | 3D Single Slice | All Axes | All Axes     | box_point__interactive__3d_single_slice__all_axes__all_axes_error__nsteps    |
| Box Point | 3D Single Slice | All Axes | All Axes FN  | box_point__interactive__3d_single_slice__all_axes__all_axes_fn_error__nsteps |
| Box Point | 2D Slice Wise   | Axial    | Axial        | box_point__interactive__2d_slice_wise__axial__axial_error__nsteps            |
| Box Point | 2D Slice Wise   | Axial    | Axial FN     | box_point__interactive__2d_slice_wise__axial__axial_fn_error__nsteps         |
| Lasso     | 3D Single Slice | All Axes | 3D           | lasso__interactive__3d_single_slice__all_axes__3d_error__nsteps              |
| Lasso     | 3D Single Slice | All Axes | 3D FN        | lasso__interactive__3d_single_slice__all_axes__3d_fn_error__nsteps           |
| Lasso     | 3D Single Slice | Axial    | Axial        | lasso__interactive__3d_single_slice__axial__axial_error__nsteps              |
| Lasso     | 3D Single Slice | Axial    | Axial FN     | lasso__interactive__3d_single_slice__axial__axial_fn_error__nsteps           |
| Lasso     | 3D Single Slice | Coronal  | Coronal      | lasso__interactive__3d_single_slice__coronal__coronal_error__nsteps          |
| Lasso     | 3D Single Slice | Sagittal | Sagittal     | lasso__interactive__3d_single_slice__sagittal__sagittal_error__nsteps        |
| Lasso     | 3D Single Slice | All Axes | All Axes     | lasso__interactive__3d_single_slice__all_axes__all_axes_error__nsteps        |
| Lasso     | 3D Single Slice | All Axes | All Axes FN  | lasso__interactive__3d_single_slice__all_axes__all_axes_fn_error__nsteps     |
| Scribble  | 3D Single Slice | All Axes | 3D           | scribble__interactive__3d_single_slice__all_axes__3d_error__nsteps           |
| Scribble  | 3D Single Slice | All Axes | 3D FN        | scribble__interactive__3d_single_slice__all_axes__3d_fn_error__nsteps        |
| Scribble  | 3D Single Slice | Axial    | Axial        | scribble__interactive__3d_single_slice__axial__axial_error__nsteps           |
| Scribble  | 3D Single Slice | Axial    | Axial FN     | scribble__interactive__3d_single_slice__axial__axial_fn_error__nsteps        |
| Scribble  | 3D Single Slice | Coronal  | Coronal      | scribble__interactive__3d_single_slice__coronal__coronal_error__nsteps       |
| Scribble  | 3D Single Slice | Sagittal | Sagittal     | scribble__interactive__3d_single_slice__sagittal__sagittal_error__nsteps     |
| Scribble  | 3D Single Slice | All Axes | All Axes     | scribble__interactive__3d_single_slice__all_axes__all_axes_error__nsteps     |
| Scribble  | 3D Single Slice | All Axes | All Axes FN  | scribble__interactive__3d_single_slice__all_axes__all_axes_fn_error__nsteps  |
| Random    | 3D Single Slice | Random   | Per type     | random__interactive__3d_single_slice__random__3d_error__10steps              |

### µSAM2's 3D evaluation protocol (`usam2_protocol.py`)

| Type        | Scope           | Source       | Error Region            | Name                                                                                    |
|-------------|-----------------|--------------|-------------------------|-----------------------------------------------------------------------------------------|
| Point       | 3D              | Axial middle | Axial worst, pos + neg  | point__interactive__3d__axial_middle__axial_worst_posneg_error__7steps                  |
| Box Point   | 3D Single Slice | Axial middle | Axial worst, pos + neg  | box_point__interactive__3d_single_slice__axial_middle__axial_worst_posneg_error__7steps |
| Lasso Point | 3D Single Slice | Axial middle | Axial worst, pos + neg  | lasso_point__interactive__3d_single_slice__axial_middle__axial_worst_posneg_error__7steps |

The protocol of µSAM2's interactive 3D evaluation (micro_sam 2.0.1, `run_interactive_segmentation_3d` with the
defaults of its evaluation script: random clicks, no correction margin, 8 iterations = initial prompt + 7 corrections),
usable with every model. Initial prompt on the middle slice of the object's extent along axis 0
(`ceil(mean(z_min, z_max))`): the cross-section's pixel farthest from its border (point), its bounding box (box), or
the cross-section itself (lasso; our addition, not part of µSAM2's protocol). Every correction: on the slice of the
object with the most wrong pixels, one positive click at a random missed pixel and one negative click at a random
wrongly added pixel (fallbacks: a correctly segmented pixel; a pixel of the object's bounding box widened by 3, outside
the object). So every step adds two clicks. Details in the module docstring.

`random` draws every interaction (the initial one included) uniformly from lasso, box, point and scribble, seeded per
case and step. Each type uses its own clean strategy: lasso, box and scribble the `all_axes__all_axes_error` one, point
`point__interactive__3d__all_axes__3d_error`. The name is kept from the benchmark v2 runs, whose box and point steps
were stochastic; the error region now depends on the type drawn.

# Interpolation Strategies

`box__static__{scope}__{source}__interpolation_{n}parts`

| Type  | Scope         | Source | Steps | Name                                                 |
|-------|---------------|--------|-------|------------------------------------------------------|
| Box   | 2D Slice Wise | 3D     | 1     | box__static__2d_per_slice__3d__interpolation_1parts  | 
| Box   | 2D Slice Wise | 3D     | 2     | box__static__2d_per_slice__3d__interpolation_2parts  | 
| Box   | 2D Slice Wise | 3D     | 4     | box__static__2d_per_slice__3d__interpolation_4parts  | 
| Box   | 2D Slice Wise | 3D     | 8     | box__static__2d_per_slice__3d__interpolation_8parts  | 
| Box   | 2D Slice Wise | 3D     | 16    | box__static__2d_per_slice__3d__interpolation_16parts | 
| Box   | 2D Slice Wise | 3D     | 32    | box__static__2d_per_slice__3d__interpolation_32parts | 
| Box   | 2D Slice Wise | 3D     | 64    | box__static__2d_per_slice__3d__interpolation_64parts | 
