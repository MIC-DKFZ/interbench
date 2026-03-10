"""Abstract base class for interactive segmentation models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from interbench.prompts.types import Prompt


class InteractiveModel(ABC):
    """Base class for all interactive segmentation model wrappers.

    Subclasses must set the class-level attributes ``name``, ``dim``, and
    ``supported_prompt_types`` and implement ``_load_model``, ``set_image``,
    and ``predict``.

    **Coordinate convention:**
    Images and prompts arrive in *canonical* (through-plane-first) voxel space
    produced by :func:`interbench.io.loading.load_nifti_canonical`.  Models
    that require a different internal representation must transform coordinates
    inside ``set_image`` / ``predict`` and map outputs back.
    """

    name: str
    dim: int  # 2 or 3
    supported_prompt_types: set[str]

    def __init__(self, checkpoint_path: str | Path | None, device: str = "cuda"):
        self.device = device
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.model = None
        self._load_model()

    @abstractmethod
    def _load_model(self) -> None:
        """Load model weights.  Called once from ``__init__``."""
        ...

    @abstractmethod
    def set_image(
        self,
        image: np.ndarray,
        spacing: np.ndarray,
        *,
        affine: np.ndarray | None = None,
        image_path: Path | None = None,
    ) -> None:
        """Set the image to segment (canonical space, axis 0 = through-plane).

        Parameters
        ----------
        image : array (D, H, W)
            Float image array in canonical order.
        spacing : array (3,)
            Voxel spacing in canonical order ``(sz, sy, sx)``.
        affine : array (4, 4), optional
            Original NIfTI affine.
        image_path : Path, optional
            Path to the original NIfTI file (for models that load from disk).
        """
        ...

    @abstractmethod
    def predict(self, prompt: Prompt) -> np.ndarray:
        """Run inference and return a binary mask in canonical space.

        Parameters
        ----------
        prompt : Prompt
            Prompt in canonical voxel coordinates.

        Returns
        -------
        pred : np.ndarray, dtype uint8
            Binary segmentation mask with the same shape as the image passed
            to :meth:`set_image`.
        """
        ...

    def supports(self, prompt: Prompt) -> bool:
        """Check whether this model supports at least one type in *prompt*."""
        return bool(self.supported_prompt_types & prompt.prompt_types)
