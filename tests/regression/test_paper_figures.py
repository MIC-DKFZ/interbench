"""The nnInteractive paper: reproduce.py must rebuild the paper's figures, tables and statistics exactly.

Runs paper/nninteractive/reproduce.py on the published result summaries (paper/nninteractive/results) and compares
- every figure data table (CSV, Markdown, text) byte for byte with the files used in the paper; the PNGs too when the
  installed matplotlib is the version the paper figures were rendered with (other versions draw slightly different
  pixels); PDF and SVG embed a creation date and are not compared,
- the statistics output byte for byte,
- every cell of Supplementary Data 1 (value and number format), and every value of Suppl. Table 4.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from conftest import REFERENCE_DIR

REPO = Path(__file__).resolve().parents[2]
PAPER = REPO / "paper" / "nninteractive"
COMPARED = {".csv", ".md", ".txt", ".png"}


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def workbook_digest(path: Path) -> str:
    from openpyxl import load_workbook

    h = hashlib.md5()
    wb = load_workbook(path)
    for sheet in wb.sheetnames:
        for row in wb[sheet].iter_rows():
            for cell in row:
                h.update(f"{sheet}|{cell.coordinate}|{cell.value!r}|{cell.number_format}\n".encode())
    return h.hexdigest()


def test_reproduce_paper(tmp_path):
    if not (PAPER / "results" / "summaries" / "main").is_dir():
        pytest.skip("no paper result summaries")
    import matplotlib

    reference = json.loads((REFERENCE_DIR / "paper_figures.json").read_text())
    proc = subprocess.run([sys.executable, str(PAPER / "reproduce.py"), "--out", str(tmp_path)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-3000:]

    figures = tmp_path / "figures"
    same_matplotlib = matplotlib.__version__ == reference["matplotlib"]
    got = {str(p.relative_to(figures)): _md5(p) for p in sorted(figures.rglob("*")) if p.suffix in COMPARED}
    expected = {k: v for k, v in reference["files"].items() if same_matplotlib or not k.endswith(".png")}
    missing = sorted(set(expected) - set(got))
    changed = sorted(k for k in expected if k in got and got[k] != expected[k])
    assert not missing and not changed, f"missing {missing[:10]}, changed {changed[:10]}"
    assert _md5(tmp_path / "statistics.txt") == reference["statistics.txt"], "statistics output changed"
    assert workbook_digest(tmp_path / "Supplementary_Data_1.xlsx") == reference["Supplementary_Data_1.xlsx"], \
        "Supplementary Data 1 changed"
    table = re.findall(r"& (\d+\.\d) & (\d+\.\d) & (\d+\.\d) \\\\", (tmp_path / "refinement_auc_table.tex").read_text())
    assert [list(v) for v in table] == reference["refinement_auc_table"], "Suppl. Table 4 changed"
    if not same_matplotlib:
        warnings.warn(f"PNGs not compared: matplotlib {matplotlib.__version__}, the paper figures were rendered "
                      f"with {reference['matplotlib']}")
