"""Rebuild every interbench-based figure, table and statistic of the paper from the published result summaries.

    python paper/nninteractive/reproduce.py [--out DIR]

Inputs (in results/, written by interbench from the benchmark runs; see README.md):
  summaries/<folder>/       `interbench pool` output of the runs behind each figure group
  objects_137_139.csv.gz    per-object results of Dataset137 and Dataset139 (`interbench objects`)
  microscopy_objects.tsv.gz per-object Dice on the 21 µSAM2 test sets (`interbench objects`)

Steps (outputs in DIR, default output/):
  1. merged/      137 + 139 (same images, different targets) merged into one dataset per image
  2. analysis/    per-case µSAM2 comparison tables (416 + 433 pooled per image)
  3. figures/     Figs. 3 and 4 and the supplementary figures from the benchmark (PNG, PDF, SVG and data tables)
  4. statistics.txt, Supplementary_Data_1.xlsx, refinement_auc_table.{csv,tex} (Suppl. Table 4)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FOLDERS = ["main", "iteration_types", "point_sampling", "prerelease"]


def run(args: list, env: dict, cwd: Path = HERE, stdout=None) -> None:
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=cwd, env=env, check=True, stdout=stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "output")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    out, results = args.out.resolve(), args.results.resolve()
    merged, analysis, figures = out / "merged", out / "analysis", out / "figures"
    env = dict(os.environ, INTERBENCH_PAPER_RESULTS=str(merged), INTERBENCH_PAPER_ANALYSIS=str(analysis),
               INTERBENCH_PAPER_FIGURES=str(figures))

    for folder in FOLDERS:
        run(["analysis/merge_shared_image_datasets.py", "--summaries", results / "summaries" / folder,
             "--objects", results / "objects_137_139.csv.gz", "--out", merged / folder], env)
    shutil.copy(results / "summaries" / "main" / "n_x_2d_point_runs.csv", merged / "main")
    run(["analysis/microscopy_per_case.py", "--objects", results / "microscopy_objects.tsv.gz", "--out", analysis],
        env)
    run(["main.py"], env, cwd=HERE / "figures")
    run(["supplementary_figures.py"], env, cwd=HERE / "figures")
    with open(out / "statistics.txt", "w") as f:
        run(["analysis/statistics.py", merged / "main"], env, stdout=f)
    run(["analysis/supplementary_data_1.py", out / "Supplementary_Data_1.xlsx"], env)
    run(["analysis/refinement_auc_table.py", merged, analysis, out], env, stdout=subprocess.DEVNULL)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
