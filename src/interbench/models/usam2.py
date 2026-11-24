"""µSAM2 wrapper — Segment Anything for Microscopy 2, volumes as SAM 2 videos.

µSAM2 (Archit et al., "Segment Anything for Microscopy 2", bioRxiv 10.64898/2026.11.12.766082; ``micro_sam`` 2.x,
https://github.com/computational-cell-analytics/micro-sam) fine-tunes SAM 2.1 for joint 2D and 3D segmentation in
light and electron microscopy. A volume is segmented as a SAM 2 video: the slices along axis 0 are the frames, prompts
(points, boxes, masks) are placed on single slices and propagated through the volume.

Two of the four microscopy generalists (``hvit_{t,s,b,l}_cells``): ``usam2_t`` = ``hvit_t_cells``, the authors'
default (their interactive evaluation runs the tiny backbone), and ``usam2_l`` = ``hvit_l_cells``, the largest and most
accurate. Weights: ``$INTERBENCH_MODELS/usam2/<model>.pt`` (micro_sam's registered files; a missing file raises, the
cluster nodes have no internet for micro_sam's own download).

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
  Boxes are converted to upstream's ``(y0, x0, y1, x1)`` with exclusive ends (regionprops convention) and pushed as
  ``PromptableSegmentation3D.add_box_prompts`` does: the box alone (SAM 2 clears the slice's points with a box), then
  the slice's earlier clicks again, one call each.
* Lassos are upstream's mask prompts (a drawn polygon, filled), positive and on one axial slice only, as
  ``PromptableSegmentation3D.add_mask_prompts`` with ``refine=True``: the lasso and its extent as a box are first
  refined into the object on its slice (SAM 2 prompt encoder + mask decoder on that slice's features), then the
  refined mask conditions the slice (``add_new_mask``). A later click on that slice replaces the mask conditioning
  there (SAM 2 keeps either a mask or points / box per slice). Scribbles stay nnInteractive-only.
* Timing: ``set_image`` is the initialization (encoding the whole volume + ``init_state``) and runs for every target,
  as nnInteractive's ``set_image`` preprocesses for every target; upstream encodes a volume once for all its objects.
  The embeddings run on this model's device only (upstream default: all visible GPUs). ``predict`` covers adding the
  prompts and the full propagation. The runner times the model construction (loading the weights; micro_sam uses no
  torch.compile) as the startup, then calls ``warmup()`` once and ``release()`` after every target, both untimed.
  ``release()`` frees host and device memory like upstream's ``reset_predictor`` (``_free_device_memory``), so every
  target starts from the device state of a fresh process: micro_sam sizes the encoder batch and the per-slice feature
  cache from the free VRAM, which the cache of earlier targets would otherwise shrink.
"""

from __future__ import annotations

import numpy as np
import torch

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.masks.mask_prompts import LassoPrompt
from interbench.prompts.prompt_types import Prompt

# At module level, like nnInteractive in its wrapper: the registry imports the libraries before the startup timing.
from micro_sam.v1.prompt_based_segmentation import _process_box
from micro_sam.v2.prompt_based_segmentation import PromptableSegmentation3D, _free_device_memory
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


def _mask_of_frame(mask_logits: torch.Tensor, height: int, width: int) -> np.ndarray:
    """Binary mask of the (single) object, cropped from the padded square frame."""
    return (mask_logits[0, 0] > 0.0).cpu().numpy()[:height, :width]


class _MicroSAM2Base(InteractiveModel):
    """µSAM2 (micro_sam 2) video predictor on the slices of a volume."""

    model_type: str
    dim = 3
    supported_prompt_types = {"points", "boxes", "lasso"}

    def _load_model(self) -> None:
        if self.checkpoint_path is None or not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"{self.name}: no checkpoint at {self.checkpoint_path}. Copy micro_sam's {self.model_type} there "
                f"(`micro_sam info --download {self.model_type}` puts it into micro_sam's cache)."
            )
        self.predictor = get_sam2_model(
            model_type=self.model_type, device=self.device, checkpoint_path=self.checkpoint_path, input_type="videos"
        )
        self.model = self.predictor
        self._state = self._slice_refiner = self._volume = None

    def warmup(self) -> None:
        """Dummy targets through every path the benchmark uses, so that one-off CUDA costs (kernel loading, cuDNN
        choices) do not land in a timed call: 32 slices (micro_sam's largest encoder batch), a click, a second click on
        the same slice (previous logits as mask input), a box, a lasso (slice refinement + ``add_new_mask``) and a
        click on the lasso's slice."""
        rng = np.random.default_rng(0)
        dummy = rng.normal(0.0, 1.0, (32, 256, 256)).astype(np.float32)
        obj = np.zeros(dummy.shape, dtype=np.uint8)
        obj[8:24, 96:160, 96:160] = 1
        dummy += 4.0 * obj
        click = Prompt(points=np.array([[16, 128, 128]]), point_labels=np.array([1]))
        two_clicks = Prompt(points=np.array([[16, 128, 128], [16, 90, 128]]), point_labels=np.array([1, 0]))
        box = Prompt(boxes=np.array([[[16, 16], [96, 159], [96, 159]]]), box_labels=np.array([1]))
        lasso = LassoPrompt._generate(obj, axis=0, slice=16)
        lasso_click = Prompt(
            image_prompts=lasso.image_prompts,
            image_prompt_labels=lasso.image_prompt_labels,
            points=np.array([[16, 90, 128]]),
            point_labels=np.array([0]),
        )
        for steps in ([click, two_clicks], [box], [lasso, lasso_click]):
            self.set_image(dummy, np.ones(3))
            for prompt in steps:
                self.predict(prompt)
            self.release()

    def release(self) -> None:
        """Drop the target's state and the volume's embeddings (several GB in host memory for a large volume), then
        upstream's ``_free_device_memory`` (gc, CUDA cache, glibc heap trim), as its ``reset_predictor`` does."""
        self._state = self._slice_refiner = self._volume = None
        _free_device_memory()

    # ------------------------------------------------------------------ #
    # Image
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def set_image(self, image, spacing, *, affine=None, image_path=None):
        # the runner's release() after the previous target already freed this (outside the timing); only references here
        self._state = self._slice_refiner = self._volume = None
        embeddings = _embeddings_to_numpy(
            precompute_image_embeddings(predictor=self.predictor, input_=image, ndim=3, verbose=False, devices=self.device)
        )
        self._state = self.predictor.init_state(volume=image, volume_embeddings=embeddings)
        self._volume = image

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
                f"{self.name} takes 2D boxes on one axial slice (axis 0), got a box over slices {int(i0)}-{int(i1)}; "
                "use an axial single-slice box strategy"
            )
        # upstream (y0, x0, y1, x1) with exclusive ends, converted by micro_sam's own helper
        box_yx = np.array([j0, k0, j1 + 1, k1 + 1])
        return int(i0), _process_box(box_yx, self._shape[1:])

    def _add_box(self, frame: int, box: np.ndarray) -> None:
        """A box alone; SAM 2 requires ``clear_old_points=True`` with a box (it replaces the slice's prompts)."""
        self.predictor.add_new_points_or_box(
            inference_state=self._state, frame_idx=int(frame), obj_id=_OBJ_ID, box=box, clear_old_points=True
        )

    def _add_click(self, frame: int, xy: np.ndarray, label: int) -> None:
        """One click (``xy``: (1, 2) in (x, y)), appended to the slice's prompts."""
        self.predictor.add_new_points_or_box(
            inference_state=self._state,
            frame_idx=int(frame),
            obj_id=_OBJ_ID,
            points=xy,
            labels=np.array([label], dtype=np.int32),
            clear_old_points=False,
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
                raise ValueError(f"{self.name} has no negative boxes; use a positive-only box strategy")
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

        new_clicks: list[tuple[int, np.ndarray, int]] = []
        if prompt.has_points:
            for (i, j, k), label in zip(prompt.points[self._n_points:], prompt.point_labels[self._n_points:]):
                new_clicks.append((int(i), np.array([[float(k), float(j)]], dtype=np.float32), int(label)))
            self._n_points = len(prompt.points)

        # As PromptableSegmentation3D.add_box_prompts: the box, then the slice's earlier clicks again.
        for frame, sam_box in new_boxes.items():
            self._add_box(frame, sam_box)
            for xy, label in self._pushed_points.get(frame, []):
                self._add_click(frame, xy, label)

        for frame, mask in new_masks:
            self._add_mask(frame, mask)

        # One call per click, appended to the slice (on an empty slice the same as upstream's initial call).
        for frame, xy, label in new_clicks:
            self._add_click(frame, xy, label)
            self._pushed_points.setdefault(frame, []).append((xy, label))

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
            seg[frame_idx] = _mask_of_frame(mask_logits, H, W)
            forward.add(frame_idx)
        if len(forward) < D:  # backward only if the forward pass did not start at slice 0
            for frame_idx, _, mask_logits in self.predictor.propagate_in_video(self._state, reverse=True):
                # slices both passes yield keep the forward result ({**reverse, **forward} upstream)
                if frame_idx not in forward:
                    seg[frame_idx] = _mask_of_frame(mask_logits, H, W)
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
