"""Vista3D wrapper — 3D point-prompted segmentation.

Upstream: MONAI VISTA ``vista3d/scripts/infer.py`` (``InferClass.infer``) and
``scripts/debugger.py``, https://github.com/Project-MONAI/VISTA.

Vista3D runs its own MONAI transform pipeline (``configs/infer.yaml``: HU scaling,
``Orientationd(RAS)``, 1.5 mm ``Spacingd``) on a NIfTI on disk, so ``set_image`` writes
the image to a temporary file.  The canonical (Z, Y, X) array is written in RAS axis
order (X, Y, Z) with the matching RAS affine (spacing and translation reversed to
(x, y, z)), so that ``Orientationd(RAS)`` sees the anatomical axes it expects.

Prompting is point-only zero-shot (``label_prompt=None``, ``prompt_class=None``, point
labels 0/1 = upstream ``get_point_label(1)``, ``debugger.py`` L59-62 / L77-79):

* Clicks are given as (x, y, z) voxel indices of the temporary file, as upstream
  expects (``debugger.py`` L78 passes the clicked nibabel (X, Y, Z) index), and mapped
  to model space with ``inv(affine) @ original_affine`` (``infer.py`` L196-200).
  They stay floats (upstream passes them on unrounded, ``infer.py`` L196-200,
  L221-225) and are only clipped to the volume.  Float clicks can raise an IndexError
  in ``connected_components_combine`` (``round()`` of a click that lies within half a
  voxel of a 128-patch's end, but inside it, gives the index 128); only when that
  happens the step is repeated with rounded clicks and a warning is logged.
* ``point_start = 0`` at every step: all accumulated clicks are re-run, the default of
  upstream ``infer(..., point_start=0)`` (``infer.py`` L174) and what the official
  debugger uses (``debugger.py`` L93; ``self.point_start = len(self.clicked_points)``
  is commented out, L141).
* ``prev_mask`` is ``batch_data["pred"]`` itself (no copy), so it carries the in-place
  largest-connected-component step that follows (``infer.py`` L254-258;
  ``get_largest_connected_component_point`` writes into its input, ``trans_utils.py``
  L235).

The prediction, which ``Invertd`` returns in the file's (X, Y, Z) grid, is thresholded
at 0.5 and transposed back to (Z, Y, X).
"""

from __future__ import annotations

import os
import tempfile
import warnings
from copy import deepcopy
from functools import partial

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

from monai.data import decollate_batch, list_data_collate
import monai


@register_model
class Vista3DModel(InteractiveModel):
    name = "vista3d"
    dim = 3
    supported_prompt_types = {"points"}
    resample_spacing = (1.5, 1.5, 1.5)  # the bundle's Spacingd

    def _load_model(self) -> None:
        from interbench.models.upstream import load, path

        # The upstream inference code (VISTA @ f73d7c2, see interbench.models.upstream) with its bundle config; the
        # checkpoint comes from INTERBENCH_MODELS instead of the config's Hugging Face download.
        infer, sliding_window, trans_utils = load(
            "vista3d", "scripts.infer", "scripts.sliding_window", "scripts.utils.trans_utils"
        )
        self._infer_wrapper = infer.infer_wrapper
        self._point_based_window_inferer = sliding_window.point_based_window_inferer
        self._largest_cc_point = trans_utils.get_largest_connected_component_point
        self.model = infer.InferClass(
            config_file=str(path("vista3d", "vista3d/configs/infer.yaml")),
            **{"infer#ckpt_name": str(self.checkpoint_path), "huggingface#enabled": False},
        )

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._orig_shape = image.shape
        self._image = image
        affine = affine if affine is not None else np.eye(4)
        # Canonical (Z, Y, X) -> RAS (X, Y, Z): reverse the voxel axes and the world axes of
        # the canonical affine (diag(sz, sy, sx) + t_zyx -> diag(sx, sy, sz) + t_xyz).
        ras_affine = np.eye(4)
        ras_affine[:3, :3] = np.asarray(affine)[:3, :3][::-1, ::-1]
        ras_affine[:3, 3] = np.asarray(affine)[:3, 3][::-1]
        ras_image = np.ascontiguousarray(np.asarray(image).transpose(2, 1, 0))

        # Vista3D needs a NIfTI on disk for its MONAI infer_transforms.
        tmpdir = tempfile.TemporaryDirectory(prefix="interbench_vista3d_")
        tmp_path = os.path.join(tmpdir.name, "image.nii.gz")
        nib.save(nib.Nifti1Image(ras_image, ras_affine), tmp_path)
        batch_data = self.model.infer_transforms({"image": tmp_path})
        tmpdir.cleanup()

        self._batch_data = list_data_collate([batch_data])
        # Reset interactive state for new image
        self._prev_mask = None

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, object | None]:
        if not prompt.has_points:
            return np.zeros(self._orig_shape, dtype=np.uint8), None

        # Pass ALL accumulated points to Vista3D, as (x, y, z) voxel indices of the RAS file
        all_pts = np.asarray(prompt.points)[:, ::-1]  # (N, 3)
        point = all_pts[np.newaxis, ...]  # (1, N, 3)
        point_label = prompt.point_labels[np.newaxis, ...]  # (1, N)

        # Transform points from file voxel space -> model space (upstream infer.py L196-200)
        point = self.model.transform_points(
            point,
            np.linalg.inv(self._batch_data["image"].affine[0])
            @ self._batch_data["image"].meta["original_affine"][0].numpy(),
        )
        # Keep floats; only clip to the valid volume range
        vol_shape = np.array(self._batch_data["image"].shape[-3:])  # (H, W, D)
        point = np.clip(np.asarray(point, dtype=np.float64), 0, vol_shape - 1)

        try:
            batch_data = self._infer(point, point_label)
        except IndexError as e:
            logger.warning(
                f"vista3d: IndexError with float clicks ({e}); "
                "repeating this step with rounded clicks"
            )
            batch_data = self._infer(np.round(point), point_label)

        output = np.copy(batch_data[0]["pred"])[0]
        output[np.isnan(output)] = 0
        seg = (output > 0.5).astype(np.uint8)
        # Invertd returns the file's (X, Y, Z) grid -> canonical (Z, Y, X)
        seg = np.ascontiguousarray(seg.transpose(2, 1, 0))
        # Quick local debug viewer: uncomment when needed.
        # self._debug_napari(prompt=prompt, seg=seg, prev_mask=self._prev_mask)
        # Return None as logits — prev_mask is kept internally in model space
        return seg, None

    def _infer(self, point: np.ndarray, point_label: np.ndarray):
        """One upstream ``InferClass.infer`` step (infer.py L184-277) on the cached batch."""
        batch_data = deepcopy(self._batch_data)
        sw_inferer = partial(self._point_based_window_inferer, point_start=0)

        device_pairs = [
            (self.device, self.device),
            (self.device, "cpu"),
            ("cpu", "cpu"),
        ]

        finished = False
        for dev_in, dev_out in device_pairs:
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")
                    with torch.cuda.amp.autocast(enabled=self.model.amp):
                        batch_data["pred"] = sw_inferer(
                            inputs=batch_data["image"].to(dev_in),
                            roi_size=self.model.patch_size,
                            sw_batch_size=1,
                            predictor=partial(self._infer_wrapper, model=self.model.model),
                            mode="gaussian",
                            overlap=0.625,
                            progress=True,
                            sw_device=self.device,
                            device=dev_out,
                            point_coords=torch.tensor(point).to(dev_in),
                            point_labels=torch.tensor(point_label).to(dev_in),
                            class_vector=None,
                            prompt_class=None,
                            prev_mask=(
                                self._prev_mask.to(dev_in) if self._prev_mask is not None else None
                            ),
                        )
                        if not hasattr(batch_data["pred"], "meta"):
                            batch_data["pred"] = monai.data.MetaTensor(
                                batch_data["pred"],
                                affine=batch_data["image"].meta["affine"],
                                meta=batch_data["image"].meta,
                            )

                    # Pre-sigmoid logits in MODEL space for the next step; same object as
                    # batch_data["pred"], so the in-place LCC below also applies to it.
                    self._prev_mask = batch_data["pred"]

                    batch_data["pred"] = self._largest_cc_point(
                        batch_data["pred"], point_coords=point, point_labels=point_label
                    )
                    batch_data["image"] = batch_data["image"].to("cpu")
                    batch_data["pred"] = batch_data["pred"].to("cpu")
                    torch.cuda.empty_cache()
                    batch_data = [
                        self.model.post_transforms(i) for i in decollate_batch(batch_data)
                    ]
                    finished = True
            except RuntimeError as e:
                if not any(x in str(e).lower() for x in ("memory", "cuda", "cudnn")):
                    raise
                finished = False
            if finished:
                break

        if not finished:
            raise RuntimeError("Vista3D inference failed due to OOM.")
        return batch_data

    def _debug_napari(
        self, prompt: Prompt, seg: np.ndarray, prev_mask: object | None = None
    ) -> None:
        """Open a quick napari viewer with image, prompts, and prediction."""
        try:
            import napari  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "napari is required for debug visualization. Install with `pip install napari pyqt5`."
            ) from exc

        viewer = napari.Viewer(title="interbench.vista3d debug")
        viewer.add_image(self._image.astype(np.float32), name="image", colormap="gray")
        viewer.add_labels(seg.astype(np.uint8), name="seg")

        if prompt.has_points:
            pts = np.asarray(prompt.points, dtype=float)
            if prompt.point_labels is not None and len(prompt.point_labels) == len(pts):
                lbs = np.asarray(prompt.point_labels, dtype=int)
                fg = pts[lbs == 1]
                bg = pts[lbs == 0]
                if len(fg) > 0:
                    viewer.add_points(fg, name="points_fg", ndim=3, size=8, face_color="lime")
                if len(bg) > 0:
                    viewer.add_points(bg, name="points_bg", ndim=3, size=8, face_color="red")
            elif len(pts) > 0:
                viewer.add_points(pts, name="points", ndim=3, size=8, face_color="cyan")

            # Last added point.
            viewer.add_points(pts[-1:], name="last_point", ndim=3, size=10, face_color="yellow")
            viewer.dims.set_point(0, int(pts[-1, 0]))

        prob: np.ndarray | None = None
        if prev_mask is not None:
            if isinstance(prev_mask, torch.Tensor):
                prob = prev_mask.detach().float().cpu().squeeze().numpy()
            else:
                prob = np.asarray(prev_mask).squeeze()
            # Model space is RAS (X, Y, Z) -> canonical (Z, Y, X)
            prob = np.ascontiguousarray(prob.transpose(2, 1, 0)) if prob.ndim == 3 else prob

            if prob.ndim == 3 and prob.shape != self._orig_shape:
                prob_t = torch.from_numpy(prob.astype(np.float32))[None, None]
                prob = F.interpolate(
                    prob_t,
                    size=tuple(self._orig_shape),
                    mode="trilinear",
                    align_corners=False,
                )[0, 0].numpy()

            if prob.ndim == 3:
                if prob.min() < 0.0 or prob.max() > 1.0:
                    prob = 1.0 / (1.0 + np.exp(-prob))
                viewer.add_image(
                    prob.astype(np.float32),
                    name="pred_prob",
                    colormap="magma",
                    opacity=0.45,
                    contrast_limits=(0.0, 1.0),
                )

        napari.run()
