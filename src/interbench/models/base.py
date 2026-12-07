"""Abstract base class for interactive segmentation models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from interbench.prompts.prompt_types import Prompt


def is_ct(modality: str | None) -> bool:
    """True for CT channels ("CT", "CT arterial", "CT_MonoE_40keV", ...), not "microCT"."""
    return modality is not None and modality.strip().upper().startswith("CT")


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

    # Physical spacing (mm, canonical z, y, x) the model resamples every volume to, or None if it does not use spacing.
    # The runner passes this spacing (and a matching affine) for datasets configured with native_grid: true.
    resample_spacing: tuple[float, float, float] | None = None

    name: str
    dim: int  # 2 or 3
    supported_prompt_types: set[str]
    # Modality of the current dataset (``dataset.json`` channel 0, e.g. "CT", "MRI"),
    # set by the runner before ``set_image``; ``None`` when unknown.
    modality: str | None = None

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
            Affine of the canonical ``(Z, Y, X)`` array: the spacing on the diagonal and the origin of the image.
        image_path : Path, optional
            Path to the original NIfTI file (for models that load from disk).
        """
        ...

    @abstractmethod
    def predict(self, prompt: Prompt) -> tuple[np.ndarray, dict | np.ndarray | None]:
        """Run inference and return a binary mask plus intermediate logits.

        Parameters
        ----------
        prompt : Prompt
            Prompt in canonical voxel coordinates.  For interactive
            refinement the ``mask`` field carries the previous iteration's
            intermediate logits (set by the runner).

        Returns
        -------
        pred : np.ndarray, dtype uint8
            Binary segmentation mask with the same shape as the image
            passed to :meth:`set_image`.
        logits : dict[int, np.ndarray] | np.ndarray | None
            Intermediate representation for the next interactive step.
            ``dict`` keyed by slice index for 2-D models, a single array
            for 3-D models, or ``None`` when not applicable.
        """
        ...

    def warmup(self) -> None:
        """Benchmark-only: pay one-off costs (kernel loading, buffers) before the first timed call.

        The runner times model construction (``__init__``: loading and the library's own warm-up, e.g.
        torch.compile) as the startup time, then calls this untimed, so neither the startup time nor the
        first target's ``set_image`` / ``predict`` include it. Default: nothing.
        """

    def release(self) -> None:
        """Benchmark-only: free per-target state; the runner calls it after every target, outside the timed calls.

        Default: nothing.
        """

    def supports(self, prompt: Prompt) -> bool:
        """Check whether this model supports every prompt type in *prompt* (the previous prediction passed as
        ``mask`` does not count)."""
        types = prompt.prompt_types - {"mask"}
        return bool(types) and types <= self.supported_prompt_types
