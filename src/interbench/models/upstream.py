"""Upstream code of the benchmarked methods, fetched at pinned commits instead of copied into this repository.

Some methods are not installable packages, so their wrappers import the code of the official repository at the
commit listed here; each keeps its own license. Fetch them once (git required):

    interbench fetch-upstream            # all of them
    interbench fetch-upstream segvol     # one

They are cloned to $INTERBENCH_UPSTREAM (default ~/.cache/interbench/upstream).

Several of these repositories ship a top-level package with the same name (``segment_anything``) or a generic one
(``utils``, ``scripts``), so each is imported in isolation: its folder goes first on ``sys.path`` for the import, and
its modules are then moved to a private namespace (``interbench_upstream.<name>.<module>``), leaving ``sys.modules``
as it was. Wrappers keep the modules they get from :func:`load`.
"""

from __future__ import annotations

import functools
import importlib
import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import torch


@dataclass(frozen=True)
class Upstream:
    url: str
    commit: str
    license: str
    packages: tuple[str, ...] = ()  # top-level packages of the repository that the wrapper imports
    subdir: str = ""  # folder of the repository that holds the packages


UPSTREAMS: dict[str, Upstream] = {
    "medsam": Upstream("https://github.com/bowang-lab/MedSAM.git", "f56b3f717daa9a717625cd3685e90af96eff2a0d",
                       "Apache-2.0", ("segment_anything",)),
    "medsam2": Upstream("https://github.com/bowang-lab/MedSAM2.git", "0037c910e8b096405447149b526fbdd5f17302a1",
                        "Apache-2.0"),
    "sammed2d": Upstream("https://github.com/OpenGVLab/SAM-Med2D.git", "b2e2188836c75d41cbf37abadd6c110fa6832639",
                         "Apache-2.0", ("segment_anything",)),
    "sammed3d": Upstream("https://github.com/uni-medical/SAM-Med3D.git", "1ebf2fe8c246ea9edcb365d874a71d52cd7b911c",
                         "Apache-2.0", ("segment_anything",)),
    "segvol": Upstream("https://github.com/BAAI-DCAI/SegVol.git", "733f71f598fa30e18bab0eac67aee6f625e13ea2", "MIT",
                       ("segment_anything_volumetric", "network", "utils")),
    "vista3d": Upstream("https://github.com/Project-MONAI/VISTA.git", "f73d7c20a73b5e6371f2879e38919d71fee34cf8",
                        "Apache-2.0", ("vista3d", "scripts"), subdir="vista3d"),
}


def upstream_root() -> Path:
    return Path(os.environ.get("INTERBENCH_UPSTREAM", Path.home() / ".cache" / "interbench" / "upstream"))


def checkout(name: str) -> Path:
    """Folder of the fetched repository (at its pinned commit)."""
    up = UPSTREAMS[name]
    return upstream_root() / f"{name}-{up.commit[:12]}"


def fetch(name: str) -> Path:
    """Clone the repository at its pinned commit, unless it is there already."""
    up = UPSTREAMS[name]
    target = checkout(name)
    if (target / ".git").is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=target.parent))
    try:
        subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", up.url, str(tmp)], check=True)
        subprocess.run(["git", "-C", str(tmp), "checkout", "--quiet", up.commit], check=True)
        head = subprocess.run(["git", "-C", str(tmp), "rev-parse", "HEAD"], check=True, capture_output=True,
                              text=True).stdout.strip()
        if head != up.commit:
            raise RuntimeError(f"{name}: checked out {head}, expected {up.commit}")
        tmp.rename(target)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return target


def path(name: str, relative: str = "") -> Path:
    """A file or folder of the fetched repository; raises with the fetch command if it is missing."""
    root = checkout(name)
    if not root.is_dir():
        raise FileNotFoundError(f"Upstream code of {name} is missing; run `interbench fetch-upstream {name}`.")
    return root / relative


@contextmanager
def torch_load_full():
    """``torch.load`` with ``weights_only=False`` while upstream code loads a checkpoint that holds more than tensors
    (torch >= 2.6 defaults to ``weights_only=True``). Only for the released checkpoints listed in the registry."""
    original = torch.load
    torch.load = functools.partial(original, weights_only=False)
    try:
        yield
    finally:
        torch.load = original


_LOADED: dict[tuple[str, str], ModuleType] = {}


def load(name: str, *modules: str) -> list[ModuleType]:
    """Import modules of an upstream repository in isolation (see the module docstring)."""
    up = UPSTREAMS[name]
    missing = [m for m in modules if (name, m) not in _LOADED]
    if missing:
        src = str(path(name, up.subdir))
        top = set(up.packages)
        saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in top}
        for k in saved:
            del sys.modules[k]
        sys.path.insert(0, src)
        # A top-level folder without __init__.py (a namespace package) would lose against a regular package of the
        # same name anywhere on sys.path (e.g. `utils`), so it is bound to this repository's folder explicitly.
        for package in top:
            folder = Path(src) / package
            if folder.is_dir() and not (folder / "__init__.py").exists():
                spec = importlib.machinery.ModuleSpec(package, None, is_package=True)
                spec.submodule_search_locations = [str(folder)]
                sys.modules[package] = importlib.util.module_from_spec(spec)
        try:
            for m in missing:
                _LOADED[(name, m)] = importlib.import_module(m)
        finally:
            sys.path.remove(src)
            ours = {k: v for k, v in sys.modules.items() if k.split(".")[0] in top}
            for k in ours:
                del sys.modules[k]
            for k, v in ours.items():
                sys.modules[f"interbench_upstream.{name}.{k}"] = v
            sys.modules.update(saved)
    return [_LOADED[(name, m)] for m in modules]


def main(names: list[str] | None = None) -> None:
    for name in names or list(UPSTREAMS):
        up = UPSTREAMS[name]
        print(f"{name}: {up.url} @ {up.commit[:12]} ({up.license}) -> {fetch(name)}")
