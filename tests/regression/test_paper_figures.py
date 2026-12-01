"""The paper figures: rendering from the published result summaries must reproduce the paper's exports.

Compares every data table (CSV, Markdown, text) byte for byte with the checksums of the files used in the paper.
PNGs are compared too when the installed matplotlib is the version the paper figures were rendered with (other
versions draw slightly different pixels). PDF and SVG embed a creation date and are not compared. Skipped when
the result summaries are not available (set INTERBENCH_PAPER_RESULTS to use another copy).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from conftest import REFERENCE_DIR

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "paper" / "nninteractive" / "figures"
RESULTS = Path(os.environ.get("INTERBENCH_PAPER_RESULTS", REPO / "paper" / "nninteractive" / "results" / "merged"))
COMPARED = {".csv", ".md", ".txt", ".png"}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_paper_figures(tmp_path):
    if not (RESULTS / "main").is_dir():
        pytest.skip(f"no paper result summaries in {RESULTS}")
    import matplotlib

    reference = json.loads((REFERENCE_DIR / "paper_figures.json").read_text())
    env = dict(os.environ, INTERBENCH_PAPER_RESULTS=str(RESULTS), INTERBENCH_PAPER_FIGURES=str(tmp_path))
    proc = subprocess.run([sys.executable, "main.py"], cwd=FIGURES, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]

    same_matplotlib = matplotlib.__version__ == reference["matplotlib"]
    got = {str(p.relative_to(tmp_path)): _md5(p) for p in sorted(tmp_path.rglob("*")) if p.suffix in COMPARED}
    expected = {k: v for k, v in reference["files"].items() if same_matplotlib or not k.endswith(".png")}
    missing = sorted(set(expected) - set(got))
    changed = sorted(k for k in expected if k in got and got[k] != expected[k])
    assert not missing and not changed, f"missing {missing[:10]}, changed {changed[:10]}"
    if not same_matplotlib:
        warnings.warn(f"PNGs not compared: matplotlib {matplotlib.__version__}, the paper figures were rendered "
                      f"with {reference['matplotlib']}")
