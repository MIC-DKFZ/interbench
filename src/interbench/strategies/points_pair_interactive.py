"""Paired point corrections: one positive and one negative click per step on the same axial slice.

Supplementary scheme for the µSAM2 comparison. SAM 2 decodes a single click on a slice with its multi-mask head, which
µSAM2 was hardly trained for (it is trained with up to 7 positive / negative clicks per corrected slice); its authors
suggested a positive and a negative click per corrected slice instead. Everything else is as in
``point__interactive__3d__axial__axial_error__10steps``, so the two schemes differ only in the pairing:

* initial prompt: one positive click on the object's largest axial cross-section (``PointStatic3DAxial``);
* slice of a correction: the axial slice with the largest connected error component (``MixedErrorRegions.
  largest_error_per_slice`` + ``MaxFGSlicer``), as in the single-click scheme;
* positive click: deepest point (2D distance-transform maximum) of the largest false-negative component on that slice;
  if the slice has none, of the correctly segmented part of the object on that slice;
* negative click: deepest point of the largest false-positive component on that slice; if the slice has none, of the
  ring between ``RING`` and ``2 * RING`` pixels outside the object on that slice;
* a slice without the object (a pure false-positive slice) gets the negative click only.

5 steps of 2 clicks = 10 correction clicks, the budget of the single-click scheme; compare the two by click count.
Components are 8-connected in 2D, inside the bounding box of ground truth and prediction (as the single-click scheme).
"""

import numpy as np
from scipy import ndimage

from interbench.prompts.error_regions import MixedErrorRegions, _largest_component, _nonzero_bbox
from interbench.prompts.points.point_utils import _edt_peak_2d
from interbench.prompts.prompt_types import Prompt
from interbench.prompts.slice_utils import MaxFGSlicer
from interbench.strategies.base import InteractivePromptStrategy
from interbench.strategies.points import PointStatic3DAxial
from interbench.strategies.registry import register_interactive_strategy

_EIGHT = np.ones((3, 3), dtype=bool)


@register_interactive_strategy
class PointPairInteractive3DAxialAxialError5Steps(InteractivePromptStrategy):
    name = "point_pair__interactive__3d__axial__axial_error__5steps"
    required_prompt_types = {"points"}
    prompt_dim = 3
    n_steps = 5
    _initial_cls = PointStatic3DAxial
    label_property = "point_labels"
    RING = 5  # negative fallback: between RING and 2 * RING pixels outside the object

    def generate_correction(self, pred: np.ndarray, gt: np.ndarray, seed: int | None = None) -> Prompt:
        gt, pred = gt > 0, pred > 0
        error_reg, _ = MixedErrorRegions.largest_error_per_slice(pred.astype(np.uint8), gt.astype(np.uint8), axis=0)
        z = MaxFGSlicer.get_slice(error_reg, axis=0)
        if z is None:
            return Prompt()

        box = _nonzero_bbox(gt, pred)  # (z, y, x) box of gt | pred; slice z lies inside it
        crop = box[1:]
        g, p = gt[z][crop], pred[z][crop]

        pos = _largest_component(g & ~p)
        if not pos.any():
            pos = g & p  # empty on a slice without the object: then no positive click
        neg = _largest_component(~g & p)
        if not neg.any() and gt[z].any():
            # the ring is taken on the full slice (it may reach outside the box)
            outer = ndimage.binary_dilation(gt[z], structure=_EIGHT, iterations=2 * self.RING)
            ring = outer & ~ndimage.binary_dilation(gt[z], structure=_EIGHT, iterations=self.RING)
            neg_full = ring
        else:
            neg_full = np.zeros(gt.shape[1:], dtype=bool)
            neg_full[crop] = neg

        pos_full = np.zeros(gt.shape[1:], dtype=bool)
        pos_full[crop] = pos

        points, labels = [], []
        for region, label in ((pos_full, 1), (neg_full, 0)):
            rc = _edt_peak_2d(region) if region.any() else None
            if rc is not None:
                points.append([z, int(rc[0]), int(rc[1])])
                labels.append(label)
        if not points:
            return Prompt()
        return Prompt(points=np.array(points, dtype=int), point_labels=np.array(labels, dtype=np.int8))
