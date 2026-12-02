"""µSAM2 wrapper — Segment Anything for Microscopy 2, volumes as SAM 2 videos.

µSAM2 (Archit et al., "Segment Anything for Microscopy 2", bioRxiv 10.64898/2026.11.12.766082; ``micro_sam`` 2.x,
https://github.com/computational-cell-analytics/micro-sam) fine-tunes SAM 2.1 for joint 2D and 3D segmentation in
light and electron microscopy. A volume is segmented as a SAM 2 video: the slices along axis 0 are the frames, prompts
(points, boxes, masks) are placed on single slices and propagated through the volume.

Two of the four microscopy generalists (``hvit_{t,s,b,l}_cells``): ``usam2_t`` = ``hvit_t_cells``, the authors'
default, and ``usam2_l`` = ``hvit_l_cells``, the largest. The EM specialists ``hvit_s_em_mito`` / ``hvit_s_em_nuclei``
are µSAM2's best case on their own structure only. Weights: ``$INTERBENCH_MODELS/usam2/<model>.pt`` (micro_sam's
registered files; a missing file raises, the cluster nodes have no internet for micro_sam's own download).

Image handling as in micro_sam's tool (2.0.1, ``sam_annotator``): ``resolve_default_tiling`` decides the tiling as every
micro_sam entry point does. A volume whose slices are larger than 768 px in y or x is encoded in in-plane tiles of
512 px with a 128 px overlap (``tile_shape (Z, 512, 512)``, ``halo (0, 128, 128)``, embeddings in an on-disk zarr
below ``$MICROSAM_CACHEDIR``, streamed) and segmented with micro_sam's ``TiledPromptableSegmentation3D``, the class the
tool uses: an object is segmented in the tiles that hold one of its prompts, stitched from the tiles' inner blocks.
Smaller volumes are encoded whole (``precompute_image_embeddings(..., ndim=3)``: 2nd / 98th percentile of the volume to
[0, 1], resize of the longest side to 1024 and padding to a square, ImageNet mean / std). The embeddings are computed
for every target: every model is reset per target in interbench (upstream encodes a volume once for all its objects;
the result is the same, only the untimed initialization is repeated).

Interaction (``INTERACTION``):

* ``"eval"`` (default): as micro_sam's 3D interactive evaluation (``micro_sam/v2/evaluation/inference.py``:
  ``run_interactive_segmentation_3d``). Every click is a correction appended to its slice (``add_new_points_or_box``
  with ``clear_old_points=False``, so SAM 2 feeds the previous logits of that slice back), and after every step the
  prompts are propagated through the whole volume (forward, then backward if the forward pass did not cover it);
  mask = logits > 0. Untiled volumes run exactly this on the video predictor with in-memory embeddings. Tiled volumes
  push the new prompts into ``TiledPromptableSegmentation3D`` in the same order (boxes, masks, then the clicks one by
  one) and propagate without early stopping; that class skips a click identical to one already on its slice. A mask
  prompt goes only to the tiles that hold some of its pixels (``add_mask_tiled``: micro_sam 2.0.1 also activates tiles
  that only its bounding box reaches, which then fail for lack of a prompt).
* ``"napari"``: one round of the tool's volume segmentation (``volumetric_segmentation_impl``) per step, with the tool's
  defaults: a slice whose only prompt is one negative point is a *stop annotation* (ends the propagation below / above
  all prompted slices, ignored between them, never pushed), identical prompts are pushed once, a round with the same
  prompts as the previous one returns the previous result, and propagation stops after two empty slices
  (``early_stop_patience = 2``), also before it reaches another prompted slice. Embeddings always on disk, as in the
  tool. With interbench's click protocol (which does not follow the tool's stop convention) this mode loses objects:
  a lone negative click below / above the object cuts it, and a correction on an edge slice whose mask comes out empty
  ends the propagation before the object (kept for reference, not used for results).

Benchmark choices / limitations:

* Prompts come from the interbench strategies, not from upstream's evaluation protocol.
* Boxes are 2D boxes on one slice of axis 0 (the frames). 3D boxes, coronal / sagittal boxes and negative boxes have no
  upstream counterpart and raise. A box is upstream's ``(y0, x0, y1, x1)`` with exclusive ends (regionprops convention),
  pushed as ``PromptableSegmentation3D.add_box_prompts`` does: the box alone (SAM 2 clears the slice's points with a
  box), then the slice's earlier clicks again.
* Lassos are upstream's mask prompts (a filled polygon on one axial slice, positive only), as
  ``PromptableSegmentation3D.add_mask_prompts(refine=True)``: refined into the object on its slice first, then the
  refined mask conditions the slice. A later click on that slice replaces the mask conditioning there. Scribbles stay
  nnInteractive-only.
* Timing: ``set_image`` is the initialization (encoding + ``init_state`` / the segmenter), outside the timed
  ``predict``, which covers adding the prompts and the propagation. The runner times the model construction as the
  startup, then calls ``warmup()`` once and ``release()`` after every target, both untimed. ``release()`` drops the
  target's state and embeddings and frees host and device memory like upstream's ``reset_predictor``
  (``_free_device_memory``), so every target starts from the device state of a fresh process (micro_sam sizes the
  encoder batch and the feature cache from the free VRAM).
"""

from __future__ import annotations

import hashlib
import shutil

import numpy as np
import torch

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

# At module level, like nnInteractive in its wrapper: the registry imports the libraries before the startup timing.
from micro_sam.util import make_temp_embedding_path
from micro_sam.v1.prompt_based_segmentation import _process_box
from micro_sam.v2.prompt_based_segmentation import (
    PromptableSegmentation3D,
    TiledPromptableSegmentation3D,
    _box_to_tiles,
    _crop_mask_to_tile,
    _free_device_memory,
)
from micro_sam.v2.util import get_sam2_model, precompute_image_embeddings, resolve_default_tiling

INTERACTION = "eval"  # "eval" (micro_sam's interactive evaluation) or "napari" (the tool's volume rounds), see above
# The tool's propagation setting in "napari" mode (UnifiedSegmentWidget.early_stop_patience; 0 would disable it).
EARLY_STOP_PATIENCE = 2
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


# --------------------------------------------------------------------------------------------------------------- #
# "napari" mode: the tool's planning of a volume round (micro_sam.sam_annotator._widgets / util), single object
# --------------------------------------------------------------------------------------------------------------- #


def bound_z_range_by_stops(prompted_slices, stop_slices, n_slices, z_range=None):
    """``_bound_z_range_by_stops``: a stop below all prompted slices ends the object below, one above all ends it
    above (the stop slice itself stays empty); a stop between prompted slices is ignored."""
    if not stop_slices or not prompted_slices:
        return z_range, []
    z_first, z_last = min(prompted_slices), max(prompted_slices)
    lower = [z for z in stop_slices if z < z_first]
    upper = [z for z in stop_slices if z > z_last]
    ignored = sorted(z for z in stop_slices if z_first <= z <= z_last)
    if not lower and not upper:
        return z_range, ignored
    z_min, z_max = (0, n_slices - 1) if z_range is None else z_range
    if lower:
        z_min = max(z_min, max(lower) + 1)
    if upper:
        z_max = min(z_max, min(upper) - 1)
    return (z_min, z_max), ignored


def plan_volume_round(points_by_slice, boxes_by_slice, masks_by_slice):
    """One round of the tool's volume segmentation for one object.

    Args:
        points_by_slice: slice -> list of ((y, x), label), in the order the points were placed.
        boxes_by_slice: slice -> list of (y0, x0, y1, x1).
        masks_by_slice: slice -> list of 2D boolean masks.

    Returns:
        plan: the pushes as (kind, slice, payload), shapes first (``_plan_volume_prompts``, standard mode).
        signatures: ``_volume_prompt_signatures`` of the plan (object id 1).
        prompted: the slices with a segmentation prompt.
        stops: the slices whose only prompt is one negative point (``collect_frame_prompts``).
    """
    slices = sorted(set(points_by_slice) | set(boxes_by_slice) | set(masks_by_slice))
    merged, shapes, stops = {}, {}, []
    for z in slices:
        pts = points_by_slice.get(z, [])
        boxes, masks = boxes_by_slice.get(z, []), masks_by_slice.get(z, [])
        # a lone negative point is a stop annotation only when the slice has no box / polygon
        if not boxes and not masks and len(pts) == 1 and pts[0][1] == 0:
            stops.append(z)
        elif pts:
            merged[z] = (
                np.array([p for p, _ in pts], dtype="float64").reshape(-1, 2),
                np.array([lab for _, lab in pts], dtype="int64"),
            )
        if boxes or masks:
            shapes[z] = (boxes, masks)

    plan = []
    for z, (boxes, masks) in shapes.items():
        if boxes:
            plan.append(("box", z, boxes))
        if masks:
            plan.append(("mask", z, masks))
    for z, (pts, labels) in merged.items():
        plan.append(("point", z, (pts, labels)))

    signatures = set()
    for kind, z, payload in plan:
        if kind == "point":
            for (y, x), label in zip(*payload):
                signatures.add(("point", 1, z, round(float(y)), round(float(x)), int(label)))
        elif kind == "box":
            for box in payload:
                signatures.add(("box", 1, z) + tuple(np.round(np.asarray(box)).astype(int).tolist()))
        else:
            for mask in payload:
                signatures.add(("mask", 1, z, hashlib.sha1(np.ascontiguousarray(mask).tobytes()).hexdigest()))
    return plan, signatures, set(merged) | set(shapes), stops


def push_volume_round(segmenter, plan) -> None:
    """``_push_volume_prompts``: the segmenter skips the prompts already in its persistent state."""
    for kind, z, payload in plan:
        if kind == "point":
            points, labels = payload
            segmenter.add_point_prompts(frame_ids=z, points=points, point_labels=labels, object_id=None)
        elif kind == "box":
            segmenter.add_box_prompts(frame_ids=z, boxes=payload, object_id=None)
        elif isinstance(segmenter, TiledPromptableSegmentation3D):
            for mask in payload:
                add_mask_tiled(segmenter, z, mask)
        else:
            segmenter.add_mask_prompts(frame_ids=z, masks=payload, object_id=None)


def add_mask_tiled(segmenter: TiledPromptableSegmentation3D, frame: int, mask: np.ndarray) -> None:
    """``TiledPromptableSegmentation3D.add_mask_prompts`` for one mask (object 1, ``refine=True``), without making tiles
    active that get no mask pixel. micro_sam 2.0.1 creates the segmenter of every tile that the mask's bounding box
    overlaps and only then skips an empty crop, which leaves a tile without any prompt; its propagation then fails
    ("No input points or masks are provided", also in the tool, e.g. for an L-shaped polygon). Upstream's own
    ``PromptableSegmentation3D.add_mask_prompts`` skips empty masks, so tiles without mask pixels are left out here;
    otherwise the calls are upstream's, in the same order."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return
    box_yx = np.array([ys.min(), xs.min(), ys.max() + 1, xs.max() + 1])
    for tid in _box_to_tiles(segmenter.tiling, segmenter.halo, box_yx):
        crop = _crop_mask_to_tile(segmenter.tiling, segmenter.halo, tid, mask)
        if crop.any():
            segmenter._get_segmenter(tid).add_mask_prompts(frame_ids=frame, masks=[crop], object_id=1, refine=True)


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
        self._state = self._segmenter = self._slice_refiner = None
        self._embeddings = self._embedding_path = None
        self.tiled = False

    def warmup(self) -> None:
        """Dummy targets, so that one-off CUDA costs do not land in the first timed call (micro_sam has no warm-up of
        its own): a 32-slice volume (the encoder runs micro_sam's largest batch) and a volume of 2 x 2 tiles for the
        tiled path; one click and one correction each."""
        rng = np.random.default_rng(0)
        for shape in ((32, 256, 256), (8, 800, 800)):
            dummy = rng.normal(0.0, 1.0, shape).astype(np.float32)
            c = shape[1] // 2
            dummy[2:-2, c - 32:c + 32, c - 32:c + 32] += 4.0
            self.set_image(dummy, np.ones(3), image_path=f"<warmup {shape}>")
            z = shape[0] // 2
            self.predict(Prompt(points=np.array([[z, c, c]]), point_labels=np.array([1])))
            self.predict(Prompt(points=np.array([[z, c, c], [z, c + 40, c + 40]]), point_labels=np.array([1, 0])))
            self.release()
        self._drop_embeddings()

    def _drop_embeddings(self) -> None:
        if self._embeddings is not None and hasattr(self._embeddings, "close"):
            self._embeddings.close()
        if self._embedding_path is not None:
            shutil.rmtree(self._embedding_path, ignore_errors=True)
        self._embeddings = self._embedding_path = None

    def release(self) -> None:
        """Drop the target's state and embeddings (several GB for a large volume), then free host and device memory as
        upstream's ``reset_predictor`` does (``_free_device_memory``: gc, CUDA cache, glibc heap trim)."""
        if self._segmenter is not None:
            self._segmenter.reset_predictor()
        if self._state is not None:
            self.predictor.reset_state(self._state)
        self._state = self._segmenter = self._slice_refiner = self._volume = None
        self._drop_embeddings()
        _free_device_memory()

    def __del__(self):
        try:
            self._drop_embeddings()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Image
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def set_image(self, image, spacing, *, affine=None, image_path=None):
        if self._state is not None or self._segmenter is not None:  # the runner's release() normally did this
            self.release()
        tile_shape, halo = resolve_default_tiling(image.shape, None, None, None)  # the tool's rule, nothing cached
        self.tiled = tile_shape is not None
        on_disk = self.tiled or INTERACTION == "napari"
        self._drop_embeddings()  # encoded for every target (see the module docstring)
        if on_disk:
            if self.tiled:  # in-plane tiles over the whole z range (AnnotatorState.initialize_predictor)
                tile_shape, halo = (image.shape[0], *tile_shape), (0, *halo)
            self._embedding_path = make_temp_embedding_path()
            self._embeddings = precompute_image_embeddings(
                predictor=self.predictor, input_=image, save_path=self._embedding_path, lazy_loading=True,
                ndim=3, tile_shape=tile_shape, halo=halo, verbose=False, devices=self.device,
            )
        else:
            self._embeddings = _embeddings_to_numpy(precompute_image_embeddings(
                predictor=self.predictor, input_=image, ndim=3, verbose=False, devices=self.device,
            ))
        if self.tiled:
            self._segmenter = TiledPromptableSegmentation3D(
                predictor=self.predictor, volume=image, volume_embeddings=self._embeddings, devices=self.device,
            )
        elif INTERACTION == "napari":
            self._segmenter = PromptableSegmentation3D(
                predictor=self.predictor, volume=image, volume_embeddings=self._embeddings, device=self.device,
            )
        else:
            self._state = self.predictor.init_state(volume=image, volume_embeddings=self._embeddings)
        self._volume = image
        self._shape = image.shape
        self._n_points = self._n_boxes = self._n_masks = 0  # accumulated prompts already pushed
        self._pushed_points: dict[int, list[tuple[np.ndarray, int]]] = {}  # frame -> [(xy, label)], untiled "eval"
        self._last_round = None  # "napari": (signatures, z range) of the previous round and its result

    # ------------------------------------------------------------------ #
    # Prompts
    # ------------------------------------------------------------------ #

    def _box_on_frame(self, box: np.ndarray) -> tuple[int, np.ndarray]:
        """Inclusive interbench box ``[[i0, i1], [j0, j1], [k0, k1]]`` -> (frame, upstream ``(y0, x0, y1, x1)``)."""
        (i0, i1), (j0, j1), (k0, k1) = np.asarray(box, dtype=float)
        if int(i0) != int(i1):
            raise ValueError(
                f"{self.name} takes 2D boxes on one axial slice (axis 0), got a box over slices {int(i0)}-{int(i1)}; "
                "use an axial single-slice box strategy"
            )
        return int(i0), np.array([j0, k0, j1 + 1, k1 + 1], dtype="float64")

    def _new_prompts(self, prompt: Prompt):
        """The prompts added since the last ``predict`` (the runner passes the accumulated prompt): boxes {frame: box_yx},
        masks [(frame, mask)], clicks [(frame, (y, x), label)] in the order they were placed."""
        new_boxes: dict[int, np.ndarray] = {}
        if prompt.has_boxes:
            if prompt.box_labels is not None and np.any(np.asarray(prompt.box_labels)[self._n_boxes:] == 0):
                raise ValueError(f"{self.name} has no negative boxes; use a positive-only box strategy")
            for box in np.asarray(prompt.boxes)[self._n_boxes:]:
                frame, box_yx = self._box_on_frame(box)
                new_boxes[frame] = box_yx
            self._n_boxes = len(prompt.boxes)
        new_masks: list[tuple[int, np.ndarray]] = []
        if prompt.has_image_prompts:
            labels = np.asarray(prompt.image_prompt_labels)
            for ip, label in zip(prompt.image_prompts[self._n_masks:], labels[self._n_masks:]):
                new_masks.append(self._lasso_mask(ip, label))
            self._n_masks = len(prompt.image_prompts)
        new_clicks: list[tuple[int, tuple[float, float], int]] = []
        if prompt.has_points:
            for (i, j, k), label in zip(prompt.points[self._n_points:], prompt.point_labels[self._n_points:]):
                new_clicks.append((int(i), (float(j), float(k)), int(label)))
            self._n_points = len(prompt.points)
        return new_boxes, new_masks, new_clicks

    def _lasso_mask(self, ip, label) -> tuple[int, np.ndarray]:
        if ip.kind != "lasso":
            raise ValueError(f"{self.name} takes lassos (mask prompts), not {ip.kind}")
        if int(label) != 1:
            raise ValueError(f"{self.name} has no negative lassos")
        (i0, i1), (j0, j1), (k0, k1) = ip.bbox  # half-open
        if i1 - i0 != 1:
            raise ValueError(f"{self.name} takes lassos on one axial slice (axis 0) only")
        mask = np.zeros(self._shape[1:], dtype=bool)
        mask[j0:j1, k0:k1] = np.asarray(ip.image)[0] > 0
        return int(i0), mask

    # untiled "eval": the video predictor directly (micro_sam's evaluation)

    def _add_box(self, frame: int, box_yx: np.ndarray) -> None:
        """A box alone; SAM 2 requires ``clear_old_points=True`` with a box (it replaces the slice's prompts)."""
        self.predictor.add_new_points_or_box(
            inference_state=self._state, frame_idx=int(frame), obj_id=_OBJ_ID,
            box=_process_box(box_yx, self._shape[1:]), clear_old_points=True,
        )

    def _add_click(self, frame: int, xy: np.ndarray, label: int) -> None:
        """One click (``xy``: (1, 2) in (x, y)), appended to the slice's prompts."""
        self.predictor.add_new_points_or_box(
            inference_state=self._state, frame_idx=int(frame), obj_id=_OBJ_ID, points=xy,
            labels=np.array([label], dtype=np.int32), clear_old_points=False,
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
            inference_state=self._state, frame_idx=int(frame), obj_id=_OBJ_ID,
            mask=self._slice_refiner._prepare_mask(refined),
        )
        self._pushed_points.pop(frame, None)  # SAM 2 drops the points of a slice that gets a mask

    def _predict_eval_untiled(self, prompt: Prompt) -> np.ndarray:
        D, H, W = self._shape
        new_boxes, new_masks, new_clicks = self._new_prompts(prompt)
        # As PromptableSegmentation3D.add_box_prompts: the box, then the slice's earlier clicks again.
        for frame, box_yx in new_boxes.items():
            self._add_box(frame, box_yx)
            for xy, label in self._pushed_points.get(frame, []):
                self._add_click(frame, xy, label)
        for frame, mask in new_masks:
            self._add_mask(frame, mask)
        # One call per click, appended to the slice (on an empty slice the same as upstream's initial call).
        for frame, (y, x), label in new_clicks:
            xy = np.array([[x, y]], dtype=np.float32)
            self._add_click(frame, xy, label)
            self._pushed_points.setdefault(frame, []).append((xy, label))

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
        return seg

    # tiled "eval": the tool's tiled segmenter, the same pushes, full propagation

    def _predict_eval_tiled(self, prompt: Prompt) -> np.ndarray:
        new_boxes, new_masks, new_clicks = self._new_prompts(prompt)
        for frame, box_yx in new_boxes.items():  # re-adds the slice's clicks itself (add_box_prompts)
            self._segmenter.add_box_prompts(frame_ids=frame, boxes=[box_yx], object_id=None)
        for frame, mask in new_masks:
            add_mask_tiled(self._segmenter, frame, mask)
        for frame, (y, x), label in new_clicks:
            self._segmenter.add_point_prompts(frame_ids=frame, points=np.array([[y, x]], dtype="float64"),
                                              point_labels=np.array([label]), object_id=None)
        return (self._segmenter.predict(early_stop_patience=None, z_range=None) != 0).astype(np.uint8)

    # "napari": one round of the tool's volume segmentation

    def _prompts_by_slice(self, prompt: Prompt):
        """The accumulated prompt of the object as the tool's layers would hold it, per slice."""
        points: dict[int, list] = {}
        boxes: dict[int, list] = {}
        masks: dict[int, list] = {}
        if prompt.has_boxes:
            labels = prompt.box_labels if prompt.box_labels is not None else np.ones(len(prompt.boxes))
            for box, label in zip(np.asarray(prompt.boxes), np.asarray(labels)):
                if int(label) != 1:
                    raise ValueError(f"{self.name} has no negative boxes; use a positive-only box strategy")
                z, box_yx = self._box_on_frame(box)
                boxes.setdefault(z, []).append(box_yx)
        if prompt.has_image_prompts:
            for ip, label in zip(prompt.image_prompts, np.asarray(prompt.image_prompt_labels)):
                z, mask = self._lasso_mask(ip, label)
                masks.setdefault(z, []).append(mask)
        if prompt.has_points:
            for (i, j, k), label in zip(prompt.points, prompt.point_labels):
                points.setdefault(int(i), []).append(((float(j), float(k)), int(label)))
        return points, boxes, masks

    def _predict_napari(self, prompt: Prompt) -> np.ndarray:
        plan, signatures, prompted, stops = plan_volume_round(*self._prompts_by_slice(prompt))
        z_range, _ = bound_z_range_by_stops(prompted, stops, self._shape[0], None)
        round_key = (frozenset(signatures), z_range)
        if self._last_round is not None and self._last_round[0] == round_key:
            # the tool does not propagate the same prompts again ("costs a full pass and drifts from the first result")
            return self._last_round[1].copy()
        self._segmenter.sync_prompt_state(signatures)
        push_volume_round(self._segmenter, plan)
        seg = self._segmenter.predict(early_stop_patience=EARLY_STOP_PATIENCE, z_range=z_range)
        pred = (seg != 0).astype(np.uint8)
        self._last_round = (round_key, pred)
        return pred.copy()

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, None]:
        if INTERACTION == "napari":
            return self._predict_napari(prompt), None
        if self.tiled:
            return self._predict_eval_tiled(prompt), None
        return self._predict_eval_untiled(prompt), None


@register_model
class MicroSAM2TinyModel(_MicroSAM2Base):
    """µSAM2 ``hvit_t_cells``: the authors' default."""

    name = "usam2_t"
    model_type = "hvit_t_cells"


@register_model
class MicroSAM2LargeModel(_MicroSAM2Base):
    """µSAM2 ``hvit_l_cells``: the largest generalist."""

    name = "usam2_l"
    model_type = "hvit_l_cells"


@register_model
class MicroSAM2EMMitoModel(_MicroSAM2Base):
    """µSAM2 ``hvit_s_em_mito``: the authors' specialist for mitochondria in EM (their Fig. 6 µSAM2*).

    Not a generalist: run it only on EM mitochondria, as µSAM2's best case there.
    """

    name = "usam2_s_em_mito"
    model_type = "hvit_s_em_mito"


@register_model
class MicroSAM2EMNucleiModel(_MicroSAM2Base):
    """µSAM2 ``hvit_s_em_nuclei``: the authors' specialist for nuclei in EM (their Fig. 6 µSAM2*).

    Not a generalist: run it only on EM nuclei, as µSAM2's best case there.
    """

    name = "usam2_s_em_nuclei"
    model_type = "hvit_s_em_nuclei"
