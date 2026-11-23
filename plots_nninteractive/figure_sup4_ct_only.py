"""Supplementary Figure 4 - Quantitative Results on the CT datasets.

Figure 3 without panel d (nnInteractive's interaction types), with the same runs, restricted to the human CT datasets of the benchmark
(``config.CT_DATASETS``): the static panels show one Dice value per CT dataset, the
curves are means over the CT datasets. The pooled values are recomputed from the
per-dataset summaries (``tables.write_dataset_subset``); the summaries used are
written to ``inputs/`` in the figure folder.
"""

from __future__ import annotations

from pathlib import Path

import figure3_quantitative
from config import CT_DATASETS, ITERATION_TYPES_INPUT, MODEL_COLORS_HYBRID, FigurePaths, model_palette
from tables import build_table, write_dataset_subset

FILENAME_PREFIX = "FigureSup4 - Quantitative Results CT Datasets"
EXPORT_SUBDIR = FILENAME_PREFIX


def create(input_dir: Path, output_dir: Path) -> FigurePaths:
    subset_dir, iteration_types = write_dataset_subset(
        input_dir, ITERATION_TYPES_INPUT, CT_DATASETS, output_dir / EXPORT_SUBDIR / "inputs"
    )
    table = build_table(subset_dir, iteration_types)
    with model_palette(MODEL_COLORS_HYBRID):
        return figure3_quantitative.plot(
            table, output_dir, subset_dir, iteration_types, FILENAME_PREFIX,
            interaction_types=False,
        )
