"""Vista3D wrapper — 3D point-prompted segmentation.

Vista3D uses its own MONAI-based transform pipeline and loads images from
disk.  The wrapper saves canonical-space data to a temporary NIfTI file when
no ``image_path`` is provided.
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

import interbench
from interbench.models.base import InteractiveModel
from interbench.models.registry import register_model
from interbench.prompts.prompt_types import Prompt

from interbench.models.utils.vista3d.scripts.infer import InferClass
from interbench.models.utils.vista3d.scripts.infer import infer_wrapper
from interbench.models.utils.vista3d.scripts.sliding_window import point_based_window_inferer
from interbench.models.utils.vista3d.scripts.utils.trans_utils import (
    get_largest_connected_component_point,
)
from monai.data import decollate_batch
import monai


@register_model
class Vista3DModel(InteractiveModel):
    name = "vista3d"
    dim = 3
    supported_prompt_types = {"points"}

    def _load_model(self) -> None:
        interbench_root = os.path.dirname(interbench.__file__)
        config_file = os.path.join(
            interbench_root, "models", "utils", "vista3d", "configs", "infer.yaml"
        )
        self.model = InferClass(
            config_file=config_file,
            checkpoint_path=str(self.checkpoint_path),
        )

    def set_image(self, image, spacing, *, affine=None, image_path=None):
        self._orig_shape = image.shape
        self._image = image
        # Vista3D needs a NIfTI on disk for its MONAI infer_transforms.
        # If we have the original path, use it; otherwise write a temp file.
        self._image_path = image_path
        self._affine = affine if affine is not None else np.eye(4)

        # Construct batch_data through the model's own transform pipeline
        from monai.data import list_data_collate

        # Fallback: save via nibabel and retry
        tmpdir = tempfile.TemporaryDirectory(prefix="interbench_vista3d_fb_")
        tmp_path = os.path.join(tmpdir.name, "image.nii.gz")
        nib.save(nib.Nifti1Image(image, self._affine), tmp_path)
        batch_data = self.model.infer_transforms({"image": tmp_path})

        self._batch_data = list_data_collate([batch_data])
        # Reset interactive state for new image
        self._prev_mask = None
        self._n_prev_points = 0

    @torch.no_grad()
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, object | None]:
        if not prompt.has_points:
            return np.zeros(self._orig_shape, dtype=np.uint8), None

        batch_data = deepcopy(self._batch_data)

        # Pass ALL accumulated points to Vista3D
        all_pts = prompt.points  # (N, 3)
        all_labels = prompt.point_labels  # (N,)
        point = all_pts[np.newaxis, ...]  # (1, N, 3)
        point_label = all_labels[np.newaxis, ...]  # (1, N)

        # Transform points from canonical voxel space → model space
        point = self.model.transform_points(
            point,
            np.linalg.inv(batch_data["image"].affine[0])
            @ batch_data["image"].meta["original_affine"][0].numpy(),
        )
        # Snap to integer voxel indices and clip to the valid volume range.
        # transform_points returns floats; connected_components_combine uses
        # round() on the local coords, so a value like 127.6 (inside-patch but
        # near the right edge) rounds to 128 → IndexError on a 128-wide patch.
        vol_shape = np.array(batch_data["image"].shape[-3:])  # (H, W, D)
        point = np.clip(np.round(np.asarray(point, dtype=np.float64)), 0, vol_shape - 1)

        # point_start: skip points already encoded in prev_mask to avoid
        # redundant inference, matching the official Vista3D interactive loop.
        point_start = self._n_prev_points if self._prev_mask is not None else 0
        sw_inferer = partial(point_based_window_inferer, point_start=point_start)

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
                            predictor=partial(infer_wrapper, model=self.model.model),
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

                    # Cache pre-sigmoid logits in MODEL space for next iteration
                    self._prev_mask = batch_data["pred"].detach().clone()
                    self._n_prev_points = len(all_pts)

                    batch_data["pred"] = get_largest_connected_component_point(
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

        output = np.copy(batch_data[0]["pred"])[0]
        output[np.isnan(output)] = 0
        seg = (output > 0.5).astype(np.uint8)
        # Quick local debug viewer: uncomment when needed.
        # self._debug_napari(prompt=prompt, seg=seg, prev_mask=self._prev_mask)
        # Return None as logits — prev_mask is kept internally in model space
        return seg, None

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

            # Vista3D inference uses the last point.
            viewer.add_points(pts[-1:], name="used_point", ndim=3, size=10, face_color="yellow")
            viewer.dims.set_point(0, int(pts[-1, 0]))

        prob: np.ndarray | None = None
        if prev_mask is not None:
            if isinstance(prev_mask, torch.Tensor):
                prob = prev_mask.detach().float().cpu().squeeze().numpy()
            else:
                prob = np.asarray(prev_mask).squeeze()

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
