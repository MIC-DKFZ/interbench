"""SAM2 video predictor variant that accepts pre-processed numpy/tensor frames.

Identical to ``sam2.sam2_video_predictor.SAM2VideoPredictor`` except that
``init_state`` takes *already preprocessed* image tensors instead of a
``video_path``.  This matches the ``SAM2VideoPredictorNPZ`` from the official
MedSAM2 repository (https://github.com/bowang-lab/MedSAM2). Adapted from SAM 2 and MedSAM2, both Apache-2.0.
"""

from __future__ import annotations

from collections import OrderedDict

import torch

from sam2.sam2_video_predictor import SAM2VideoPredictor


class SAM2VideoPredictorNPZ(SAM2VideoPredictor):
    """Video predictor that accepts pre-processed image tensors."""

    @torch.inference_mode()
    def init_state(
        self,
        images: torch.Tensor,
        video_height: int,
        video_width: int,
        offload_video_to_cpu: bool = False,
        offload_state_to_cpu: bool = False,
    ):
        """Initialize an inference state from pre-processed image tensors.

        Parameters
        ----------
        images : torch.Tensor
            Pre-processed frames of shape ``(D, 3, H_model, W_model)``.
        video_height : int
            Original (pre-resize) frame height.
        video_width : int
            Original (pre-resize) frame width.
        """
        compute_device = self.device
        inference_state = {}
        inference_state["images"] = images
        inference_state["num_frames"] = len(images)
        inference_state["offload_video_to_cpu"] = offload_video_to_cpu
        inference_state["offload_state_to_cpu"] = offload_state_to_cpu
        inference_state["video_height"] = video_height
        inference_state["video_width"] = video_width
        inference_state["device"] = compute_device
        if offload_state_to_cpu:
            inference_state["storage_device"] = torch.device("cpu")
        else:
            inference_state["storage_device"] = compute_device
        inference_state["point_inputs_per_obj"] = {}
        inference_state["mask_inputs_per_obj"] = {}
        inference_state["cached_features"] = {}
        inference_state["constants"] = {}
        inference_state["obj_id_to_idx"] = OrderedDict()
        inference_state["obj_idx_to_id"] = OrderedDict()
        inference_state["obj_ids"] = []
        inference_state["output_dict_per_obj"] = {}
        inference_state["temp_output_dict_per_obj"] = {}
        # The installed sam2 package may use either the old key layout
        # (consolidated_frame_inds + output_dict + tracking_has_started +
        #  frames_already_tracked) or the newer one (frames_tracked_per_obj).
        # We set both to stay compatible with either version.
        inference_state["consolidated_frame_inds"] = {
            "cond_frame_outputs": set(),
            "non_cond_frame_outputs": set(),
        }
        inference_state["output_dict"] = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }
        inference_state["tracking_has_started"] = False
        inference_state["frames_already_tracked"] = {}
        inference_state["frames_tracked_per_obj"] = {}
        # Warm up the visual backbone on frame 0
        self._get_image_feature(inference_state, frame_idx=0, batch_size=1)
        return inference_state
