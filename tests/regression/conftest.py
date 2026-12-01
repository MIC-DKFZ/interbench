"""Shared fixtures for the regression tests.

The tests compare the current code against reference outputs stored in ``reference/``. To (re)record the references
from the current code, run with ``INTERBENCH_REGRESSION_RECORD=1``. Only re-record when a change of results is
intended, and say so in the commit.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
REFERENCE_DIR = HERE / "reference"
RECORD = os.environ.get("INTERBENCH_REGRESSION_RECORD") == "1"

from phantom import write_dataset  # noqa: E402


@pytest.fixture(scope="session")
def data_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("interbench_data")
    write_dataset(root)
    return root


@pytest.fixture(autouse=True)
def _data_env(data_root, monkeypatch):
    monkeypatch.setenv("INTERBENCH_DATA", str(data_root))


def check_reference(name: str, data: dict) -> None:
    """Record *data* as reference *name* (record mode) or assert that it equals the stored reference."""
    path = REFERENCE_DIR / f"{name}.json"
    if RECORD:
        REFERENCE_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        return
    if not path.exists():
        pytest.fail(f"no reference {path.name}; record it with INTERBENCH_REGRESSION_RECORD=1")
    expected = json.loads(path.read_text())
    data = json.loads(json.dumps(data))  # same JSON types as the stored reference
    missing = sorted(set(expected) - set(data))
    extra = sorted(set(data) - set(expected))
    changed = sorted(k for k in set(expected) & set(data) if expected[k] != data[k])
    if missing or extra or changed:
        lines = [f"{name}: {len(changed)} changed, {len(missing)} missing, {len(extra)} new entries"]
        for k in changed[:15]:
            lines.append(f"  changed {k}:\n    expected {expected[k]}\n    got      {data[k]}")
        lines += [f"  missing {k}" for k in missing[:10]] + [f"  new {k}" for k in extra[:10]]
        pytest.fail("\n".join(lines))
