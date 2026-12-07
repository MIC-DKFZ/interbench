# Prompt strategies

A prompt strategy simulates a user from the reference annotation of one target object. A static strategy gives one
prompt. An interactive strategy gives an initial prompt and then one correction per step, computed from the error of
the method's previous prediction. All prompts are deterministic for a given seed, and the seed of every object is
derived from the run seed, dataset, strategy, case and label.

## Names

`<prompt>__<mode>__<placement>__<location>[__<correction>]__<N>steps`, for example
`point__interactive__3d__axial__axial_error__10steps`: a point on the axial slice with the largest cross-section of the
target, then 10 corrective points, each in the largest error on any axial slice.

| Part | Value | Meaning |
|---|---|---|
| prompt | `point`, `box`, `lasso`, `scribble` | one prompt type throughout |
| | `box_point`, `lasso_point` | a box or a lasso first, then points as corrections |
| | `lasso_then_scribble` | a lasso first, then scribbles as corrections |
| | `point_pair` | a positive and a negative point per correction (5 steps, the same 10 correction points as the 10-step schemes) |
| | `random` | a prompt type drawn at random at every step (lasso, box, point or scribble) |
| mode | `static`, `interactive` | one prompt, or an initial prompt followed by corrections |
| placement | `3d` | one prompt for the whole volume: a point, or the 3D bounding box with location `3d` |
| | `3d_single_slice` | a 2D prompt (box, lasso, scribble) on one slice of the volume, for volumetric methods |
| | `2d_slice_wise` | one prompt on every slice that contains the target, for 2D methods |
| | `2d_per_slice__3d__interpolation_<K>parts` | static boxes on every slice of the target: the target is split along the axial axis into K parts, and each slice gets the in-plane box of its part (K = 1: the extent of the 3D bounding box on every slice) |
| location | `axial`, `coronal`, `sagittal` | the slice with the largest cross-section of the target in that plane |
| | `all_axes` | the slice with the largest cross-section over all three planes |
| | `3d` | in 3D: the most interior voxel of the target |
| | `random`, `random_axial` | a random voxel of the target, or a random axial slice through it |
| correction | `axial_error` (or `coronal_error`, `sagittal_error`) | in the largest 2D error region of any slice in that plane |
| | `all_axes_error` | in the largest 2D error region of any slice in any of the three planes |
| | `3d_error` | in the largest 3D connected component of the error |
| | `..._fn_error` | missed voxels only, so every correction is positive |

All interactive strategies have 10 steps (`point_pair` 5). For another number of steps, subclass a strategy and set
`n_steps` and `name`.

## How prompts are made

- **Points** sit at the most interior voxel of the region (the maximum of its Euclidean distance transform), on the
  chosen slice or in 3D.
- **Boxes** are the tight bounding box of the region, on one slice (2D) or in 3D. In a `Prompt`, boxes have inclusive
  ends, `[[z0, z1], [y0, y1], [x0, x1]]`.
- **Lassos** are the target's exact cross-section on the chosen slice, an ideal lasso. Holes stay holes, and separate
  parts of the target on that slice form one lasso.
- **Scribbles** are the skeleton of that cross-section, drawn two pixels wide.
- **Corrections** are placed in the largest connected error region, which is either missed target (a positive
  prompt) or segmented background (a negative prompt). With `fn_error`, only missed target counts.
- **Early end.** When a prediction reaches a Dice of 1, or there is no error left to correct, the remaining steps repeat
  the last prediction and are recorded with a prediction time of 0 s.

2D methods get one prompt on every slice that contains the target, both initially and for every correction (on every
slice that still has an error). Volumetric methods get one prompt per step.

## All registered strategies

`python scripts/print_interaction_options.py` prints this list.

Static:

```text
point__static__2d_slice_wise__axial
point__static__3d__3d
point__static__3d__all_axes
point__static__3d__axial
point__static__3d__coronal
point__static__3d__random
point__static__3d__sagittal
box__static__2d_per_slice__3d__interpolation_16parts
box__static__2d_per_slice__3d__interpolation_1parts
box__static__2d_per_slice__3d__interpolation_2parts
box__static__2d_per_slice__3d__interpolation_32parts
box__static__2d_per_slice__3d__interpolation_4parts
box__static__2d_per_slice__3d__interpolation_64parts
box__static__2d_per_slice__3d__interpolation_8parts
box__static__2d_slice_wise__axial
box__static__3d__3d
box__static__3d_single_slice__all_axes
box__static__3d_single_slice__axial
box__static__3d_single_slice__coronal
box__static__3d_single_slice__random_axial
box__static__3d_single_slice__sagittal
lasso__static__3d_single_slice__all_axes
lasso__static__3d_single_slice__axial
lasso__static__3d_single_slice__coronal
lasso__static__3d_single_slice__sagittal
scribble__static__3d_single_slice__all_axes
scribble__static__3d_single_slice__axial
scribble__static__3d_single_slice__coronal
scribble__static__3d_single_slice__sagittal
```

Interactive:

```text
point__interactive__2d_slice_wise__axial__axial_error__10steps
point__interactive__2d_slice_wise__axial__axial_fn_error__10steps
point__interactive__3d__3d__3d_error__10steps
point__interactive__3d__3d__3d_fn_error__10steps
point__interactive__3d__all_axes__3d_error__10steps
point__interactive__3d__all_axes__3d_fn_error__10steps
point__interactive__3d__all_axes__all_axes_error__10steps
point__interactive__3d__all_axes__all_axes_fn_error__10steps
point__interactive__3d__axial__axial_error__10steps
point__interactive__3d__axial__axial_fn_error__10steps
point__interactive__3d__random__3d_error__10steps
point__interactive__3d__random__3d_fn_error__10steps
box__interactive__2d_slice_wise__axial__axial_error__10steps
box__interactive__2d_slice_wise__axial__axial_fn_error__10steps
box__interactive__3d__3d__3d_error__10steps
box__interactive__3d__3d__3d_fn_error__10steps
box__interactive__3d_single_slice__all_axes__3d_error__10steps
box__interactive__3d_single_slice__all_axes__3d_fn_error__10steps
box__interactive__3d_single_slice__all_axes__all_axes_error__10steps
box__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps
box__interactive__3d_single_slice__axial__axial_error__10steps
box__interactive__3d_single_slice__axial__axial_fn_error__10steps
box__interactive__3d_single_slice__coronal__coronal_error__10steps
box__interactive__3d_single_slice__sagittal__sagittal_error__10steps
lasso__interactive__3d_single_slice__all_axes__3d_error__10steps
lasso__interactive__3d_single_slice__all_axes__3d_fn_error__10steps
lasso__interactive__3d_single_slice__all_axes__all_axes_error__10steps
lasso__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps
lasso__interactive__3d_single_slice__axial__axial_error__10steps
lasso__interactive__3d_single_slice__axial__axial_fn_error__10steps
lasso__interactive__3d_single_slice__coronal__coronal_error__10steps
lasso__interactive__3d_single_slice__sagittal__sagittal_error__10steps
scribble__interactive__3d_single_slice__all_axes__3d_error__10steps
scribble__interactive__3d_single_slice__all_axes__3d_fn_error__10steps
scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps
scribble__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps
scribble__interactive__3d_single_slice__axial__axial_error__10steps
scribble__interactive__3d_single_slice__axial__axial_fn_error__10steps
scribble__interactive__3d_single_slice__coronal__coronal_error__10steps
scribble__interactive__3d_single_slice__sagittal__sagittal_error__10steps
box_point__interactive__2d_slice_wise__axial__axial_error__10steps
box_point__interactive__2d_slice_wise__axial__axial_fn_error__10steps
box_point__interactive__3d__3d__3d_error__10steps
box_point__interactive__3d__3d__3d_fn_error__10steps
box_point__interactive__3d_single_slice__all_axes__3d_error__10steps
box_point__interactive__3d_single_slice__all_axes__3d_fn_error__10steps
box_point__interactive__3d_single_slice__all_axes__all_axes_error__10steps
box_point__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps
box_point__interactive__3d_single_slice__axial__all_axes_error__10steps
box_point__interactive__3d_single_slice__axial__axial_error__10steps
box_point__interactive__3d_single_slice__axial__axial_fn_error__10steps
lasso_point__interactive__3d_single_slice__axial__axial_error__10steps
lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps
lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_fn_error__10steps
point_pair__interactive__3d__axial__axial_error__5steps
random__interactive__3d_single_slice__random__3d_error__10steps
```

## Adding a strategy

Subclass `PromptStrategy` (static) or one of the `InteractivePromptStrategy` bases in `base.py`, give it a `name`,
`prompt_dim` and `required_prompt_types`, decorate it with `@register_static_strategy` or
`@register_interactive_strategy` from `registry.py`, and import its module in `__init__.py`. A model runs a strategy
only if it supports every prompt type the strategy uses.
