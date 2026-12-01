"""Recipes and job lists (CPU, instant).

The paper recipes must produce exactly the result cells the paper's figures and tables read: every results group,
model, strategy and dataset, no more and no fewer.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from interbench.config import load_config
from interbench.jobs import expand, load_recipes, write_jobs

from conftest import REFERENCE_DIR

REPO = Path(__file__).resolve().parents[2]
RECIPES = REPO / "paper" / "nninteractive" / "recipes.yaml"
PROFILE = REPO / "examples" / "cluster_profiles" / "lsf_example.yaml"


def test_paper_recipes_cover_exactly_the_paper_cells():
    expected = set(json.loads((REFERENCE_DIR / "paper_cells.json").read_text())["cells"])
    got = {f"{j.recipe}|{j.model}|{j.strategy}|{j.dataset}" for j in expand(load_recipes(RECIPES), unique=False)}
    assert got == expected, f"missing {sorted(expected - got)[:5]}, extra {sorted(got - expected)[:5]}"


def test_job_list(tmp_path):
    parts = tmp_path / "parts.yaml"
    parts.write_text("81: 3\n")
    jobs = write_jobs(RECIPES, tmp_path / "jobs", select=["main", "point_sampling"], results_dir="/results",
                      parts_path=parts, profile_path=PROFILE)
    recipes = load_recipes(RECIPES)
    unique_runs = {(j.model, j.strategy, j.dataset) for j in expand(recipes, ["main", "point_sampling"], unique=False)}
    assert {(j.model, j.strategy, j.dataset) for j in jobs} == unique_runs  # shared runs listed once
    assert sum(j.dataset == 81 for j in jobs) == 3 * sum(1 for r in unique_runs if r[2] == 81)  # 3 shards of 81
    lines = (tmp_path / "jobs" / "jobs.txt").read_text().splitlines()
    submit = (tmp_path / "jobs" / "submit.sh").read_text().splitlines()[1:]
    assert len(lines) == len(submit) == len(jobs)
    timed = [s for s, j in zip(submit, jobs) if j.timed]
    assert timed and all("j_exclusive=yes" in s for s in timed)
    assert all("j_exclusive" not in s for s, j in zip(submit, jobs) if not j.timed)
    cfg = load_config(next((tmp_path / "jobs" / "configs" / "main").glob("vista3d__*.yaml")))
    native = set(yaml.safe_load(RECIPES.read_text())["datasets"]["native_grid"])
    assert {d.identifier for d in cfg.datasets if d.native_grid} == native & {d.identifier for d in cfg.datasets}
