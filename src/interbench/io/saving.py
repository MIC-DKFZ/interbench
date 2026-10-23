"""Saving predictions, prompts, and metadata."""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import os
import queue
import signal
import sys
import traceback
from contextlib import contextmanager
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Callable, Iterator

import nibabel as nib
import numpy as np
from nibabel.fileholders import FileHolder
from nibabel.openers import ImageOpener

from interbench.prompts.prompt_types import Prompt


def save_prediction(pred: np.ndarray, affine: np.ndarray, path: Path) -> None:
    """Save a binary segmentation mask as compressed NIfTI."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(pred.astype(np.uint8), affine)
    nib.save(img, str(path))


def save_prediction_nifti(img: nib.Nifti1Image, path: Path) -> None:
    """Save a pre-built NIfTI image (e.g. from inv_transform)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(path))


def save_prompt(prompt: Prompt, path: Path) -> None:
    prompt.save(path)


def save_json(payload, path: Path) -> None:
    """Write *payload* as JSON to *path* atomically (temp file + ``os.replace``).

    The rename is atomic, so a job killed mid-write never leaves a half-written
    file: readers see either the old file or the complete new one.  This matters
    for the meta and results files that the evaluation completeness check reads.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_case_meta(
    meta: dict,
    path: Path,
) -> None:
    """Save per-case metadata (gt_path, label_id, etc.) for later evaluation."""
    save_json(meta, path)


def load_json(path: Path) -> dict:
    try:
        with open(path) as f:
            return json.load(f)

    except Exception as e:
        print(f"Failed to load JSON: {path}")
        print(f"Error: {e}")
        raise


# ---------------------------------------------------------------------- #
# Background export
# ---------------------------------------------------------------------- #


class _PausableWriter:
    """File-like wrapper that calls *checkpoint* before every ``write``.

    nibabel writes the voxel data in many small ``write`` calls and the gzip
    compression happens inside them, so a worker parked here holds no CPU.
    """

    def __init__(self, fileobj, checkpoint: Callable[[], None]):
        self._fileobj = fileobj
        self._checkpoint = checkpoint

    def write(self, data) -> int:
        self._checkpoint()
        return self._fileobj.write(data)

    def read(self, size: int = -1) -> bytes:
        # nibabel only accepts file objects that define both read and write.
        return self._fileobj.read(size)

    def __getattr__(self, name):
        return getattr(self._fileobj, name)


def _write_nifti_gz(img: nib.Nifti1Image, path: Path, checkpoint: Callable[[], None]) -> None:
    """Write *img* to *path* (``.nii.gz``) byte for byte like ``nib.save``.

    The file is written under a temporary name and renamed when complete, so an
    interrupted run never leaves a truncated prediction behind.
    """
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as raw:
        # Same header as nibabel's DeterministicGzipFile: no file name, mtime 0.
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw,
            compresslevel=ImageOpener.default_compresslevel,
            mtime=0,
        ) as gz:
            img.to_file_map({"image": FileHolder(fileobj=_PausableWriter(gz, checkpoint))})
    os.replace(tmp, path)


class _PauseGate:
    """Pause switch shared by :class:`ExportPool` and its worker processes.

    ``depth`` counts active pauses, ``running`` the workers that are exporting
    and not parked. A pause waits until ``running`` drops to zero.
    """

    def __init__(self, ctx):
        self._cond = ctx.Condition()
        self._depth = ctx.RawValue("i", 0)
        self._running = ctx.RawValue("i", 0)

    def enter(self) -> None:
        """Begin an export, waiting while paused."""
        with self._cond:
            while self._depth.value:
                self._cond.wait()
            self._running.value += 1

    def leave(self) -> None:
        with self._cond:
            self._running.value -= 1
            self._cond.notify_all()

    def checkpoint(self) -> None:
        """Park the calling worker while paused."""
        with self._cond:
            if not self._depth.value:
                return
            self._running.value -= 1
            self._cond.notify_all()
            while self._depth.value:
                self._cond.wait()
            self._running.value += 1

    def pause(self, check_workers: Callable[[], None]) -> None:
        with self._cond:
            self._depth.value += 1
        try:
            with self._cond:
                while self._running.value:
                    if not self._cond.wait(timeout=1.0):
                        check_workers()
        except BaseException:
            self.resume()
            raise

    def resume(self) -> None:
        with self._cond:
            self._depth.value -= 1
            self._cond.notify_all()


def _export(pred, inv_transform, pred_path: Path, json_files: dict[Path, dict], checkpoint) -> None:
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    _write_nifti_gz(inv_transform(pred), pred_path, checkpoint)
    for path, data in json_files.items():
        save_case_meta(data, path)


def _export_worker(jobs, done, gate: _PauseGate) -> None:
    """Worker process loop: export jobs until the ``None`` sentinel arrives."""
    # Ctrl-C goes to the whole process group; the parent decides when to stop and
    # still drains the queue on its way out.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    attached: dict[int, SharedMemory] = {}
    while (job := jobs.get()) is not None:
        slot, shm_name, shape, inv_transform, pred_path, json_files = job
        error = None
        try:
            if slot not in attached or attached[slot].name != shm_name:
                if slot in attached:
                    attached[slot].close()
                attached[slot] = SharedMemory(name=shm_name)
            pred = np.ndarray(shape, dtype=np.uint8, buffer=attached[slot].buf)
            gate.enter()
            try:
                _export(pred, inv_transform, pred_path, json_files, gate.checkpoint)
            finally:
                gate.leave()
                del pred  # release the view so the slot's mapping can be closed later
        except BaseException:
            error = f"{pred_path}:\n{traceback.format_exc()}"
        done.put((slot, error))
    for shm in attached.values():
        shm.close()


class ExportPool:
    """Write predictions, prompts and metadata from a pool of worker processes.

    Writing full-size ``.nii.gz`` predictions is CPU-bound gzip work that
    otherwise blocks the benchmark loop. Worker processes (not threads) do it so
    that nothing competes with the benchmark process for the GIL.

    * **Bounded RAM:** each prediction is copied into one of
      ``n_workers + max_queued`` reusable shared-memory slots. ``submit`` blocks
      while all slots are in use, so at most that many predictions are held.
      The copy also casts to uint8, so the model may reuse or modify its output
      buffer right after ``submit`` returns.
    * **Clean timings:** inside :meth:`paused` every worker is parked at its next
      ``write`` call (one image slice away at most) and resumes on exit. Wrap
      every timed model call in it so that measured times never overlap with
      exports.
    * **Resumable output:** a job writes the prediction (temp file, then rename)
      before its JSON files, in the order given, so the last JSON file only exists
      once everything before it is complete.
    * **Errors** in a worker are raised from the next :meth:`submit` or from
      :meth:`close`.

    The workers are forked, so create the pool before CUDA is initialized (in
    practice: before loading a model). With ``n_workers=0`` every job is written
    synchronously inside ``submit``.
    """

    def __init__(self, n_workers: int = 6, max_queued: int = 4):
        if n_workers < 0 or max_queued < 0:
            raise ValueError(f"need n_workers >= 0 and max_queued >= 0, got {n_workers}, {max_queued}")
        self._workers: list = []
        self._errors: list[str] = []
        if n_workers == 0:
            return
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            raise RuntimeError("ExportPool forks its workers; create it before CUDA is initialized")
        # Forked workers attach to the slots, which registers them with the resource
        # tracker. Start the tracker first so that all processes share one; a worker's
        # own tracker would unlink the parent's live slots when that worker exits.
        resource_tracker.ensure_running()
        ctx = mp.get_context("fork")
        self._jobs = ctx.SimpleQueue()  # no feeder thread in this process
        self._done = ctx.Queue()
        self._gate = _PauseGate(ctx)
        self._slots: list[SharedMemory | None] = [None] * (n_workers + max_queued)
        self._free = list(reversed(range(len(self._slots))))  # stack: reuse slots that are already mapped
        self._workers = [
            ctx.Process(
                target=_export_worker,
                args=(self._jobs, self._done, self._gate),
                name=f"interbench-export-{i}",
                daemon=True,
            )
            for i in range(n_workers)
        ]
        for worker in self._workers:
            worker.start()

    def submit(
        self,
        pred: np.ndarray,
        inv_transform: Callable[[np.ndarray], nib.Nifti1Image],
        pred_path: Path,
        json_files: dict[Path, dict],
    ) -> None:
        """Queue one export: ``inv_transform(pred)`` as uint8 to *pred_path*, then *json_files*.

        *inv_transform* and *json_files* are pickled to the worker.
        """
        pred_path = Path(pred_path)
        if not self._workers:
            _export(pred.astype(np.uint8, copy=False), inv_transform, pred_path, json_files, lambda: None)
            return
        self._collect(block=False)
        self._raise_error()
        slot = self._acquire_slot()
        shm = self._slots[slot]
        if shm is None or shm.size < pred.size:
            if shm is not None:
                shm.close()
                shm.unlink()
            shm = self._slots[slot] = SharedMemory(create=True, size=max(pred.size, 1))
        np.copyto(np.ndarray(pred.shape, dtype=np.uint8, buffer=shm.buf), pred, casting="unsafe")
        self._jobs.put((slot, shm.name, pred.shape, inv_transform, pred_path, json_files))

    @contextmanager
    def paused(self) -> Iterator[None]:
        """Park all workers for the duration of the ``with`` block."""
        if not self._workers:
            yield
            return
        self._gate.pause(self._check_workers)
        try:
            yield
        finally:
            self._gate.resume()

    def close(self) -> None:
        """Finish every queued export, stop the workers and raise any export error."""
        if self._workers:
            try:
                while len(self._free) < len(self._slots):
                    self._collect(block=True)
                for _ in self._workers:
                    self._jobs.put(None)
                for worker in self._workers:
                    worker.join()
            finally:
                self._workers = []
                for shm in self._slots:
                    if shm is not None:
                        shm.close()
                        shm.unlink()
                self._slots = []
        self._raise_error()

    def _acquire_slot(self) -> int:
        while not self._free:
            self._collect(block=True)
        return self._free.pop()

    def _collect(self, block: bool) -> None:
        """Free the slots of finished exports; with *block*, wait for at least one."""
        while True:
            try:
                slot, error = self._done.get(timeout=1.0) if block else self._done.get_nowait()
            except queue.Empty:
                if not block:
                    return
                self._check_workers()
                continue
            self._free.append(slot)
            if error is not None:
                self._errors.append(error)
            block = False

    def _check_workers(self) -> None:
        for worker in self._workers:
            if not worker.is_alive():
                raise RuntimeError(f"export worker {worker.name} died with exit code {worker.exitcode}")

    def _raise_error(self) -> None:
        if self._errors:
            raise RuntimeError(f"background export failed: {self._errors.pop(0)}")
