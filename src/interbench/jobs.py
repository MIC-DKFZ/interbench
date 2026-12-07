"""Job lists from recipes: which models, prompt strategies and datasets to run, written as one command per job.

A recipe file names dataset groups and recipes. Each recipe is a list of run blocks (models x strategies) on one
dataset group. ``interbench jobs`` writes one config per recipe, model and strategy and one ``interbench run`` command
per job (one model, strategy and dataset, optionally split into case shards):

    interbench jobs --recipes recipes.yaml --out jobs/ [--select main] [--results-dir R] [--parts parts.yaml]
                    [--profile cluster_profile.yaml]

Without ``--profile`` the commands are written as they are (``jobs/jobs.txt``), to run with any scheduler, e.g.
``xargs`` or a job array. With a profile they are wrapped for a cluster scheduler (``jobs/submit.sh``); see
``examples/cluster_profiles/`` for a blueprint. Timed runs (``timed: true`` in a run block) get the profile's
``gpu_timed`` request, so their inference times are measured with the GPU to themselves.

Recipe file::

    datasets:                       # dataset groups
      evaluation: [81, 96, 137]
      native_grid: [81]             # optional: datasets to run on the native voxel grid (config option native_grid)
    seeds: [42]
    recipes:
      main:
        datasets: evaluation
        runs:
          - models: [sam, sam2]
            strategies: [point__interactive__2d_slice_wise__axial__axial_error__10steps]
            timed: true
          - models: [usam2_s_em_mito]
            strategies: [point__interactive__3d__axial__axial_error__10steps]
            only_datasets: [399, 410]   # optional: only these datasets of the group

Model and strategy names are checked before anything is written.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Job:
    recipe: str
    model: str
    strategy: str
    dataset: int
    part: int
    nparts: int
    timed: bool

    @property
    def name(self) -> str:
        shard = f"_p{self.part}of{self.nparts}" if self.nparts > 1 else ""
        return f"{self.recipe}__{self.model}__{self.strategy}__{self.dataset:03d}{shard}"


def load_recipes(path: Path) -> dict:
    with open(path) as f:
        recipes = yaml.safe_load(f)
    from interbench.config import validate_names

    groups = recipes.get("datasets", {})
    for name, recipe in recipes["recipes"].items():
        if recipe["datasets"] not in groups:
            raise ValueError(f"recipe {name}: unknown dataset group {recipe['datasets']!r}")
        for block in recipe["runs"]:
            validate_names(block["models"], block["strategies"], where=f"{path}: recipe {name}")
    return recipes


def expand(recipes: dict, select: list[str] | None = None, parts: dict[int, int] | None = None,
           unique: bool = True) -> list[Job]:
    """Every job of the selected recipes (all recipes by default), in recipe order. A run that several recipes share
    (same model, strategy, dataset and shard) is listed once, under the first recipe, unless ``unique`` is False."""
    jobs, seen = [], set()
    for name, recipe in recipes["recipes"].items():
        if select and name not in select:
            continue
        datasets = recipes["datasets"][recipe["datasets"]]
        for block in recipe["runs"]:
            only = set(block.get("only_datasets", datasets))
            for model in block["models"]:
                for strategy in block["strategies"]:
                    for dataset in datasets:
                        if dataset not in only:
                            continue
                        nparts = (parts or {}).get(dataset, 1)
                        for part in range(nparts):
                            key = (model, strategy, int(dataset), part, nparts)
                            if unique and key in seen:
                                continue
                            seen.add(key)
                            jobs.append(Job(name, model, strategy, int(dataset), part, nparts,
                                            bool(block.get("timed", False))))
    return jobs


def write_configs(recipes: dict, jobs: list[Job], out: Path) -> dict[tuple[str, str, str], Path]:
    """One config per recipe, model and strategy, listing the recipe's datasets."""
    native = set(recipes.get("datasets", {}).get("native_grid", []))
    seeds = recipes.get("seeds", [42])
    paths = {}
    for job in jobs:
        key = (job.recipe, job.model, job.strategy)
        if key in paths:
            continue
        datasets = recipes["datasets"][recipes["recipes"][job.recipe]["datasets"]]
        cfg = {
            "seeds": seeds,
            "models": [job.model],
            "datasets": [{"identifier": int(d), "excluded_labels": [0], **({"native_grid": True} if d in native else {})}
                         for d in datasets],
            "prompting": {"prompt_strategies": [job.strategy]},
        }
        path = out / "configs" / job.recipe / f"{job.model}__{job.strategy}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        paths[key] = path
    return paths


def run_command(job: Job, config: Path, results_dir: str | None) -> str:
    cmd = ["interbench", "run", "-c", str(config), "--datasets", str(job.dataset)]
    if job.nparts > 1:
        cmd += ["--part", str(job.part), "--nparts", str(job.nparts)]
    if results_dir:
        cmd += ["--results-dir", results_dir]
    return shlex.join(cmd)


def lsf_command(job: Job, command: str, profile: dict) -> str:
    gpu = profile["gpu_timed"] if job.timed else profile["gpu"]
    payload = f"{profile['setup']} && {command}" if profile.get("setup") else command
    parts = ["bsub", "-q", profile["queue"], "-J", job.name, "-gpu", gpu]
    if profile.get("log_dir"):
        parts += ["-o", f"{profile['log_dir']}/{job.name}.log"]
    extra = profile.get("extra", "")
    return " ".join(p for p in (shlex.join(parts), extra.strip(), shlex.quote(payload)) if p)


SCHEDULERS = {"lsf": lsf_command}


def write_jobs(recipes_path: Path, out: Path, select: list[str] | None = None, results_dir: str | None = None,
               parts_path: Path | None = None, profile_path: Path | None = None) -> list[Job]:
    recipes = load_recipes(recipes_path)
    parts = {int(k): int(v) for k, v in (yaml.safe_load(parts_path.read_text()) or {}).items()} if parts_path else None
    jobs = expand(recipes, select, parts)
    out.mkdir(parents=True, exist_ok=True)
    configs = write_configs(recipes, jobs, out)
    commands = [run_command(j, configs[(j.recipe, j.model, j.strategy)], results_dir) for j in jobs]
    (out / "jobs.txt").write_text("\n".join(commands) + "\n")
    with open(out / "jobs.tsv", "w") as f:
        f.write("name\trecipe\tmodel\tstrategy\tdataset\tpart\tnparts\ttimed\n")
        for j in jobs:
            f.write(f"{j.name}\t{j.recipe}\t{j.model}\t{j.strategy}\t{j.dataset}\t{j.part}\t{j.nparts}\t{j.timed}\n")
    if profile_path:
        profile = yaml.safe_load(Path(profile_path).read_text())
        wrap = SCHEDULERS[profile["scheduler"]]
        lines = ["#!/bin/bash"] + [wrap(j, c, profile) for j, c in zip(jobs, commands)]
        (out / "submit.sh").write_text("\n".join(lines) + "\n")
    return jobs
