"""µSAM2 wrapper — Segment Anything for Microscopy 2, volumes as SAM 2 videos.

µSAM2 (Archit et al., "Segment Anything for Microscopy 2", bioRxiv 10.64898/2026.11.12.766082; ``micro_sam`` 2.x,
https://github.com/computational-cell-analytics/micro-sam) fine-tunes SAM 2.1 for joint 2D and 3D segmentation in
light and electron microscopy. A volume is segmented as a SAM 2 video: the slices along axis 0 are the frames, prompts
(points, boxes, masks) are placed on single slices and propagated through the volume.

Two of the four microscopy generalists (``hvit_{t,s,b,l}_cells``): ``usam2_t`` = ``hvit_t_cells``, the authors'
default (their interactive evaluation runs the tiny backbone), and ``usam2_l`` = ``hvit_l_cells``, the largest and most
accurate. Weights: ``$INTERBENCH_MODELS/usam2/<model>.pt`` if it exists, else micro_sam downloads the registered weights
into its cache (``$MICROSAM_CACHEDIR``, default ``~/.cache/micro_sam``).

The wrapper follows the 3D interactive evaluation of the release, ``micro_sam/v2/evaluation/inference.py`` (2.0.1:
``run_interactive_segmentation_3d``, ``_get_iteratively_prompted_segmentation_per_image_dir``):

* model: ``get_sam2_model(..., input_type="videos")``, micro_sam's video predictor that takes precomputed embeddings
  (it turns every corrected frame into a conditioning frame, as in training);
* the whole volume is encoded (``precompute_image_embeddings(..., ndim=3)``: 2nd / 98th percentile of the whole
  volume to [0, 1], resize of the longest side to 1024 and padding to a square, ImageNet mean / std), then
  ``init_state``;
* the initial prompt is one ``add_new_points_or_box`` call on its slice; every later click is its own call with
  ``clear_old_points=False`` on the same state, so SAM 2 feeds the previous logits of that slice back;
* after every step: ``propagate_in_video`` forward, then backward if the forward pass did not cover the volume;
  mask = logits > 0, cropped from the padded square frame.

Benchmark choices / limitations:

* Prompts come from the interbench strategies, not from upstream's click protocol (one positive and one negative
  click on the worst slice).
* Boxes are 2D boxes on one slice of axis 0 (the frames). 3D boxes, coronal / sagittal boxes and negative boxes have no
  upstream counterpart and raise, so use the axial single-slice box strategies (``box__static__3d_single_slice__axial``).
  Boxes are converted to upstream's ``(y0, x0, y1, x1)`` with exclusive ends (regionprops convention).
* Lassos are upstream's mask prompts (a drawn polygon, filled), positive and on one axial slice only, as
  ``PromptableSegmentation3D.add_mask_prompts`` with ``refine=True``: the lasso and its extent as a box are first
  refined into the object on its slice (SAM 2 prompt encoder + mask decoder on that slice's features), then the
  refined mask conditions the slice (``add_new_mask``). A later click on that slice replaces the mask conditioning
  there (SAM 2 keeps either a mask or points / box per slice). Scribbles stay nnInteractive-only.
* Timing: ``set_image`` is the initialization (encoding the whole volume + ``init_state``) and runs for every target,
  as nnInteractive's ``set_image`` preprocesses for every target; upstream encodes a volume once for all its objects.
  The embeddings run on this model's device only (upstream default: all visible GPUs) with upstream's batch size,
  which it picks from the free VRAM. ``predict`` covers adding the prompts and the full propagation. The runner times
  the model construction (loading the weights; micro_sam uses no torch.compile) as the startup, then calls
  ``warmup()``: a dummy ``set_image`` + ``predict`` that keeps one-off CUDA costs out of the timed calls.
"""

from __future__ import annotations

import gc

import numpy as np
import torch
from loguru import logger

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

# At module level, like nnInteractive in its wrapper: the registry imports the libraries before the startup timing.
from micro_sam.v1.prompt_based_segmentation import _process_box
from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D, _trim_cpu_heap
from micro_sam.v2.util import get_sam2_model, precompute_image_embeddings

_OBJ_ID = 1


def _embeddings_to_numpy(embeddings):
    """Embeddings as CPU arrays, as micro_sam's evaluation passes them to ``init_state``
    (``_embedding_tensors_to_numpy`` in ``micro_sam/v2/evaluation/inference.py``)."""
    if hasattr(embeddings, "detach"):
        return embeddings.detach().cpu().numpy()
    if isinstance(embeddings, list):
        return [_embeddings_to_numpy(v) for v in embeddings]
    if isinstance(embeddings, tuple):
        return tuple(_embeddings_to_numpy(v) for v in embeddings)
    if isinstance(embeddings, dict):
        return {k: _embeddings_to_numpy(v) for k, v in embeddings.items()}
    return embeddings


class _MicroSAM2Base(InteractiveModel):
    """µSAM2 (micro_sam 2) video predictor on the slices of a volume."""

    model_type: str
    dim = 3
    supported_prompt_types = {"points", "boxes", "lasso"}

    def _load_model(self) -> None:
        checkpoint = self.checkpoint_path if self.checkpoint_path and self.checkpoint_path.is_file() else None
        if checkpoint is None:
            logger.info(f"{self.name}: no checkpoint at {self.checkpoint_path}, using micro_sam's {self.model_type}")
        self.predictor = get_sam2_model(
            model_type=self.model_type, device=self.device, checkpoint_path=checkpoint, input_type="videos"
        )
        self.model = self.predictor
        self._state = None

    def warmup(self) -> None:
        """One dummy target, so that one-off CUDA costs do not land in the first timed call."""
        rng = np.random.default_rng(0)
        dummy = rng.normal(0.0, 1.0, (8, 256, 256)).astype(np.float32)
        dummy[2:6, 96:160, 96:160] += 4.0
        self.set_image(dummy, np.ones(3))
        self.predict(Prompt(points=np.array([[4, 128, 128]]), point_labels=np.array([1])))
        self.release()

    def release(self) -> None:
        """Drop the target's state and the volume's embeddings (several GB in host memory for a large volume) and
        hand the freed heap back (glibc keeps it otherwise; upstream's ``_trim_cpu_heap``). The CUDA cache stays."""
        self._state = None
        self._slice_refiner = None
        self._volume = None
        gc.collect()
        _trim_cpu_heap()

    # ------------------------------------------------------------------ #
    # Image
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def set_image(self, image, spacing, *, affine=None, image_path=None):
        # the runner's release() after the previous target already freed this (outside the timing); only references here
        self._state = self._slice_refiner = self._volume = None
        volume = np.ascontiguousarray(image, dtype=np.float32)
        embeddings = _embeddings_to_numpy(
            precompute_image_embeddings(
                predictor=self.predictor, input_=volume, ndim=3, verbose=False, devices=self.device
            )
        )
        self._state = self.predictor.init_state(volume=volume, volume_embeddings=embeddings)
        self._volume = volume
        self._slice_refiner = None

        self._shape = image.shape
        self._n_points = 0  # accumulated points already pushed to the state
        self._n_boxes = 0
        self._n_masks = 0
        self._pushed_points: dict[int, list[tuple[np.ndarray, int]]] = {}  # frame -> [(xy, label)]

    # ------------------------------------------------------------------ #
    # Prompts
    # ------------------------------------------------------------------ #

    def _box_on_frame(self, box: np.ndarray) -> tuple[int, np.ndarray]:
        """Inclusive interbench box ``[[i0, i1], [j0, j1], [k0, k1]]`` -> (frame, SAM 2 box ``x0, y0, x1, y1``)."""
        (i0, i1), (j0, j1), (k0, k1) = np.asarray(box, dtype=float)
        if int(i0) != int(i1):
            raise ValueError(
                f"usam2 takes 2D boxes on one axial slice (axis 0), got a box over slices {int(i0)}-{int(i1)}; "
                "use an axial single-slice box strategy"
            )
        # upstream (y0, x0, y1, x1) with exclusive ends, converted by micro_sam's own helper
        box_yx = np.array([j0, k0, j1 + 1, k1 + 1])
        return int(i0), _process_box(box_yx, self._shape[1:])

    def _add(self, frame: int, points_xy=None, labels=None, box=None, clear_old_points=True) -> None:
        self.predictor.add_new_points_or_box(
            inference_state=self._state,
            frame_idx=int(frame),
            obj_id=_OBJ_ID,
            points=points_xy,
            labels=labels,
            box=box,
            clear_old_points=clear_old_points,
        )

    def _add_mask(self, frame: int, mask: np.ndarray) -> None:
        """Upstream ``PromptableSegmentation3D.add_mask_prompts(refine=True)`` for one mask on one slice."""
        if self._slice_refiner is None:
            # upstream's own methods on this state; built without __init__, which would make a new state
            refiner = PromptableSegmentation3D.__new__(PromptableSegmentation3D)
            refiner.predictor, refiner.inference_state, refiner.volume = self.predictor, self._state, self._volume
            refiner._image_style_trafo = None
            self._slice_refiner = refiner
        ys, xs = np.nonzero(mask)
        box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype="float32")
        refined = self._slice_refiner._image_style_predict(frame, box=box, mask=mask)
        self.predictor.add_new_mask(
            inference_state=self._state,
            frame_idx=int(frame),
            obj_id=_OBJ_ID,
            mask=self._slice_refiner._prepare_mask(refined),
        )
        self._pushed_points.pop(frame, None)  # SAM 2 drops the points of a slice that gets a mask

    def _push_new_prompts(self, prompt: Prompt) -> None:
        """Push the prompts added since the last ``predict`` (the runner passes the accumulated prompt)."""
        new_boxes: dict[int, np.ndarray] = {}
        if prompt.has_boxes:
            if prompt.box_labels is not None and np.any(np.asarray(prompt.box_labels)[self._n_boxes:] == 0):
                raise ValueError("usam2 has no negative boxes; use a positive-only box strategy")
            for box in np.asarray(prompt.boxes)[self._n_boxes:]:
                frame, sam_box = self._box_on_frame(box)
                new_boxes[frame] = sam_box
            self._n_boxes = len(prompt.boxes)

        new_masks: list[tuple[int, np.ndarray]] = []
        if prompt.has_image_prompts:
            labels = np.asarray(prompt.image_prompt_labels)
            for ip, label in zip(prompt.image_prompts[self._n_masks:], labels[self._n_masks:]):
                if ip.kind != "lasso":
                    raise ValueError(f"{self.name} takes lassos (mask prompts), not {ip.kind}")
                if int(label) != 1:
                    raise ValueError(f"{self.name} has no negative lassos")
                (i0, i1), (j0, j1), (k0, k1) = ip.bbox  # half-open
                if i1 - i0 != 1:
                    raise ValueError(f"{self.name} takes lassos on one axial slice (axis 0) only")
                mask = np.zeros(self._shape[1:], dtype=bool)
                mask[j0:j1, k0:k1] = np.asarray(ip.image)[0] > 0
                new_masks.append((int(i0), mask))
            self._n_masks = len(prompt.image_prompts)

        new_points: list[tuple[int, np.ndarray, int]] = []
        if prompt.has_points:
            for (i, j, k), label in zip(prompt.points[self._n_points:], prompt.point_labels[self._n_points:]):
                new_points.append((int(i), np.array([[float(k), float(j)]], dtype=np.float32), int(label)))
            self._n_points = len(prompt.points)

        # A box replaces what the object carries on its slice (SAM 2 requires clear_old_points=True with a box).
        # Points of the same step on that slice go into the same call; earlier points there are added back.
        for frame, sam_box in new_boxes.items():
            same = [(xy, lab) for f, xy, lab in new_points if f == frame]
            new_points = [p for p in new_points if p[0] != frame]
            pts = same if same else None
            self._add(
                frame,
                points_xy=np.concatenate([xy for xy, _ in pts]) if pts else None,
                labels=np.array([lab for _, lab in pts], dtype=np.int32) if pts else None,
                box=sam_box,
                clear_old_points=True,
            )
            earlier = self._pushed_points.get(frame, [])
            for xy, lab in earlier:
                self._add(frame, points_xy=xy, labels=np.array([lab], dtype=np.int32), clear_old_points=False)
            self._pushed_points[frame] = earlier + (same or [])

        for frame, mask in new_masks:
            self._add_mask(frame, mask)

        # One call per click, appended to the slice (on an empty slice the same as upstream's initial call).
        for frame, xy, lab in new_points:
            self._add(frame, points_xy=xy, labels=np.array([lab], dtype=np.int32), clear_old_points=False)
            self._pushed_points.setdefault(frame, []).append((xy, lab))

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        D, H, W = self._shape
        self._push_new_prompts(prompt)

        seg = np.zeros((D, H, W), dtype=np.uint8)
        forward = set()
        for frame_idx, _, mask_logits in self.predictor.propagate_in_video(self._state):
            seg[frame_idx] = (mask_logits[0, 0] > 0.0).cpu().numpy()[:H, :W]
            forward.add(frame_idx)
        if len(forward) < D:  # backward only if the forward pass did not start at slice 0
            for frame_idx, _, mask_logits in self.predictor.propagate_in_video(self._state, reverse=True):
                # slices both passes yield keep the forward result ({**reverse, **forward} upstream)
                if frame_idx not in forward:
                    seg[frame_idx] = (mask_logits[0, 0] > 0.0).cpu().numpy()[:H, :W]
        return seg, None


@register_model
class MicroSAM2TinyModel(_MicroSAM2Base):
    """µSAM2 ``hvit_t_cells``: the authors' default."""

    name = "usam2_t"
    model_type = "hvit_t_cells"


@register_model
class MicroSAM2LargeModel(_MicroSAM2Base):
    """µSAM2 ``hvit_l_cells``: the largest generalist, best case."""

    name = "usam2_l"
    model_type = "hvit_l_cells"
