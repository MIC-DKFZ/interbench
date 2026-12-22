"""Framework edge cases: pooling paths and curves, label groups, dataset lookup, registries, config checks (CPU, seconds)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from loguru import logger

from interbench.config import load_config
from interbench.evaluation.collect_results import process_results
from interbench.io.datasets import get_dataset_path, get_label_dict
from interbench.jobs import Job, lsf_command


def _summary(root, model, dataset, strategy, iteration, dice, stored_dataset=None):
    folder = root / model / dataset / strategy / "seed42" / (iteration or "")
    folder.mkdir(parents=True, exist_ok=True)
    record = {"model": model, "dataset": stored_dataset or dataset, "strategy": strategy, "n_cases": 2,
              "mean_dice": dice, "mean_time": 0.1}
    if iteration:
        record["iter"] = iteration
    (folder / "results_summary.json").write_text(json.dumps(record))


def test_pool_takes_names_from_the_folders(tmp_path):
    root = tmp_path / "Datasets_shared" / "results"  # a folder above the results root starts with "Dataset"
    _summary(root, "m", "Dataset001", "box__static__3d__3d", None, 0.5, stored_dataset="stale")
    for i in range(11):
        _summary(root, "m", "Dataset001", "point__interactive__3d__axial__axial_error__10steps", f"iter_{i}", 0.5)
    process_results(root)
    static = pd.read_csv(root / "dice_summary.csv")
    assert list(static.columns) == ["model", "strategy", "seed", "Dataset001", "mean"]
    inter = pd.read_csv(root / "dice_summary_interactive.csv")
    assert inter[["dataset", "strategy"]].values.tolist() == [
        ["Dataset001", "point__interactive__3d__axial__axial_error__10steps"]]
    assert inter["auc"].iloc[0] == 0.5


def test_pool_warns_about_misnamed_step_folders(tmp_path):
    root = tmp_path / "results"
    folders = {
        "Dataset001": ["iter_0", "iter_1", "iter_2", "iter_02"],  # a leftover next to the real step
        "Dataset002": ["iter0", "iter-1", "iter_02"],  # no valid step: the dataset stays, as an incomplete curve
    }
    for dataset, names in folders.items():
        for name in names:
            _summary(root, "m", dataset, "point__2steps", name, 0.1 if name == "iter_02" else 0.7)

    messages = []
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        process_results(root)
    finally:
        logger.remove(sink)

    assert sum("Not counted as a step" in m for m in messages) == 4
    curves = pd.read_csv(root / "dice_summary_interactive.csv").set_index("dataset")
    assert curves.loc["Dataset001", "iter_2"] == pytest.approx(0.7)
    assert curves.loc["Dataset001", "auc"] == pytest.approx(0.7)
    assert np.isnan(curves.loc["Dataset002", "auc"])
    dense = pd.read_csv(root / "dice_summary_interactive_dense.csv")
    assert dense.loc[0, "n_datasets"] == 2
    assert np.isnan(dense.loc[0, "auc"])


def test_auc_of_incomplete_and_short_curves(tmp_path):
    root = tmp_path / "results"
    s10 = "point__interactive__3d__axial__axial_error__10steps"
    for i in range(11):
        _summary(root, "m", "Dataset001", s10, f"iter_{i}", 0.5)
    for i in range(6):  # Dataset002 stopped after step 5
        _summary(root, "m", "Dataset002", s10, f"iter_{i}", 0.7)
    pair = "point_pair__interactive__3d__axial__axial_error__5steps"
    for i in range(6):
        _summary(root, "m", "Dataset001", pair, f"iter_{i}", 0.1 * i)
    process_results(root)
    per_dataset = pd.read_csv(root / "dice_summary_interactive.csv").set_index(["dataset", "strategy"])["auc"]
    assert per_dataset[("Dataset001", s10)] == 0.5
    assert np.isnan(per_dataset[("Dataset002", s10)])
    assert per_dataset[("Dataset001", pair)] == pytest.approx(0.25)  # mean over its 6 points, not NaN
    dense = pd.read_csv(root / "dice_summary_interactive_dense.csv").set_index("strategy")
    assert np.isnan(dense.loc[s10, "auc"])  # the two datasets cover different steps
    assert dense.loc[pair, "auc"] == pytest.approx(0.25)


@pytest.mark.parametrize("score", [0.5, np.nan])
def test_pool_keeps_datasets_with_undefined_dice(tmp_path, score):
    root = tmp_path / "results"
    strategy = "point_pair__interactive__3d__axial__axial_error__5steps"
    for i in range(6):
        _summary(root, "m", "Dataset001", strategy, f"iter_{i}", score)
        _summary(root, "m", "Dataset002", strategy, f"iter_{i}", np.nan)

    process_results(root)

    dense = pd.read_csv(root / "dice_summary_interactive_dense.csv")
    assert len(dense) == 1
    assert dense.loc[0, "n_datasets"] == 2
    assert np.isnan(dense.loc[0, "auc"])
    np.testing.assert_equal(dense.loc[0, "iter_0"], score)
    per_dataset = pd.read_csv(root / "dice_summary_interactive.csv").set_index("dataset")
    assert set(per_dataset.index) == {"Dataset001", "Dataset002"}
    assert np.isnan(per_dataset.loc["Dataset002", "auc"])


def test_label_groups(tmp_path):
    (tmp_path / "dataset.json").write_text(json.dumps({"labels": {"background": 0, "a": 1}}))
    (tmp_path / "dataset_interbench.json").write_text(json.dumps(
        {"labels": {"background": 0, "nodule": [4, 5, 5], "other": [5, 6], "gone": [7]}}))
    assert get_label_dict(tmp_path, [0, 7]) == {"nodule": [4, 5], "other": [6]}
    (tmp_path / "dataset_interbench.json").unlink()
    (tmp_path / "dataset.json").write_text(json.dumps({"labels": {"background": 0, "whole tumor": [1, 2, 3]}}))
    with pytest.raises(ValueError, match="dataset_interbench.json"):
        get_label_dict(tmp_path)


def test_dataset_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERBENCH_DATA", str(tmp_path))
    (tmp_path / "Dataset1400_Other").mkdir()
    (tmp_path / "Dataset140_Lung").mkdir()
    assert get_dataset_path(140).name == "Dataset140_Lung"
    (tmp_path / "Dataset140_Copy").mkdir()
    with pytest.raises(ValueError):
        get_dataset_path(140)
    with pytest.raises(FileNotFoundError):
        get_dataset_path(141)


def test_custom_model_keeps_the_builtins():
    from interbench.models import registry
    from interbench.models.base import InteractiveModel

    @registry.register_model
    class _Mine(InteractiveModel):
        name = "regression_custom_model"
        dim = 3
        supported_prompt_types = {"points"}

    registry._register_all()
    assert "regression_custom_model" in registry.MODEL_REGISTRY
    assert "nninteractive" in registry.MODEL_REGISTRY or "nninteractive" in registry._UNAVAILABLE_MODELS
    assert "regression_custom_model" in registry.known_model_names()


@pytest.mark.parametrize("extra, error", [
    ("n_workers: 4\n", "unknown key"),
    ("prompting:\n  prompt_strategies: [no_such_strategy]\n", "unknown prompt strategy"),
])
def test_config_checks(tmp_path, extra, error):
    text = "seeds: [42]\nmodels: [nninteractive]\ndatasets:\n  - identifier: 81\n"
    if not extra.startswith("prompting"):
        text += "prompting:\n  prompt_strategies: [box__static__3d__3d]\n"
    (tmp_path / "cfg.yaml").write_text(text + extra)
    with pytest.raises(ValueError, match=error):
        load_config(tmp_path / "cfg.yaml")
    (tmp_path / "cfg.yaml").write_text(text.replace("[nninteractive]", "[no_such_model]")
                                       + "prompting:\n  prompt_strategies: [box__static__3d__3d]\n")
    with pytest.raises(ValueError, match="unknown model"):
        load_config(tmp_path / "cfg.yaml")


def test_lsf_command_keeps_the_payload():
    job = Job("main", "sam", "s", 1, 0, 1, False)
    line = lsf_command(job, "echo 'a  b'", {"queue": "q", "gpu": "num=1", "extra": ""})
    assert "a  b" in line and "  " not in line.replace("a  b", "")
