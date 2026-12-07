#!/usr/bin/env python3
"""Write provenance.md (and a pip freeze) into a results root: what produced the results in it.

    python scripts/write_provenance.py --results-dir /path/to/results --configs jobs/configs --models nninteractive usam2_l ...

Records host, date, the git state of interbench and of the editable checkouts it runs with (nnInteractive, nnU-Net,
...), package versions, the checkpoint files of the models with their md5, the configs folder and the dataset.json md5
of every dataset in INTERBENCH_DATA that a config lists. Run it once per results root before launching jobs, and
again if anything in the environment changes.
"""

import argparse
import datetime
import hashlib
import importlib.metadata as md
import json
import os
import platform
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ["torch", "torchvision", "numpy", "nnInteractive", "nnunetv2", "micro_sam", "SAM-2", "batchgenerators",
            "batchgeneratorsv2", "dynamic_network_architectures", "SimpleITK", "nibabel", "interbench"]


def sh(cmd, cwd=None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # noqa: BLE001 - provenance should never fail on one entry
        return f"<{e}>"


def git_state(path: Path) -> str:
    if not (path / ".git").exists():
        return f"{path}: not a git checkout"
    head = sh("git log -1 --format='%H %cd %s' --date=iso", path)
    branch = sh("git rev-parse --abbrev-ref HEAD", path)
    dirty = sh("git status --porcelain --untracked-files=no", path)
    return f"{path}: {branch} {head}" + (f"\n  UNCOMMITTED CHANGES:\n  " + dirty.replace("\n", "\n  ") if dirty else "")


def editable_paths() -> dict:
    out = {}
    for dist in md.distributions():
        try:
            direct = dist.read_text("direct_url.json")
        except FileNotFoundError:
            direct = None
        if direct and json.loads(direct).get("dir_info", {}).get("editable"):
            out[dist.metadata["Name"]] = Path(json.loads(direct)["url"].removeprefix("file://"))
    return out


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_files(model: str) -> list[Path]:
    from interbench.models.registry import CHECKPOINT_REGISTRY
    base = Path(os.environ["INTERBENCH_MODELS"]) / CHECKPOINT_REGISTRY[model]
    if base.is_file():
        return [base]
    return sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in (".pth", ".pt", ".json"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--configs", required=True, help="folder of the configs the results root is run with")
    args = parser.parse_args()
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")

    lines = [f"# Provenance of {out}", "", f"written {stamp} on {socket.gethostname()} ({platform.platform()})",
             f"python {platform.python_version()}, conda env {os.environ.get('CONDA_DEFAULT_ENV')}", ""]
    lines += ["## git", "", "```", git_state(ROOT)]
    for name, path in sorted(editable_paths().items()):
        if path.resolve() != ROOT.resolve():
            lines.append(f"[{name}] " + git_state(path))
    lines += ["```", "", "## packages", "", "```"]
    for p in PACKAGES:
        try:
            lines.append(f"{p} {md.version(p)}")
        except md.PackageNotFoundError:
            lines.append(f"{p} not installed")
    lines.append(sh("python -c \"import torch; print('torch cuda', torch.version.cuda, 'cudnn', "
                    "torch.backends.cudnn.version())\""))
    lines += ["```", "", "## environment", "", "```"]
    for k in ("INTERBENCH_DATA", "INTERBENCH_MODELS", "INTERBENCH_UPSTREAM", "OMP_NUM_THREADS"):
        lines.append(f"{k}={os.environ.get(k)}")
    lines += ["```", "", "## checkpoints (md5)", "", "```"]
    for m in args.models:
        for f in checkpoint_files(m):
            lines.append(f"{m}: {f} {md5(f)}")
    lines += ["```", "", "## configs", "", "```"]
    cfg_root = Path(args.configs) if Path(args.configs).is_absolute() else ROOT / args.configs
    cfgs = sorted(cfg_root.rglob("*.yaml"))
    ids = set()
    for c in cfgs:
        lines.append(f"{c.relative_to(ROOT) if c.is_relative_to(ROOT) else c} {md5(c)}")
        ids |= {int(x) for x in sh(f"grep -oE 'identifier: [0-9]+' {c} | cut -d' ' -f2").split()}
    lines += ["```", "", "## datasets (dataset.json md5)", "", "```"]
    data = Path(os.environ["INTERBENCH_DATA"])
    for i in sorted(ids):
        for d in sorted(data.glob(f"Dataset{i:03d}_*")):
            lines.append(f"{d.name} {md5(d / 'dataset.json')}")
    lines += ["```", ""]

    (out / f"pip_freeze_{stamp}.txt").write_text(sh("pip freeze") + "\n")
    (out / "provenance.md").write_text("\n".join(lines))
    print(f"wrote {out / 'provenance.md'}")


if __name__ == "__main__":
    main()
