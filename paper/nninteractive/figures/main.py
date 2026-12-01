"""Render every paper figure.

    python main.py

Each figure writes png, svg and pdf plus its tables into its own folder under
OUTPUT_DIR. See README.md for the layout and HANDOVER.md for how to add another.
"""

from __future__ import annotations

from config import INPUT_DIR, OUTPUT_DIR
import figure3_quantitative
import figure4_annotation_time
import figure_dev1_box_point_time
import figure_dev2_best_config_time
import figure_sup1_costs
import figure_sup2_sensitivity
import figure_sup3_point_sampling
import figure_sup4_ct_only
import table_sup1_overview

FIGURES = [
    figure3_quantitative,
    figure4_annotation_time,
    figure_sup1_costs,
    figure_sup2_sensitivity,
    figure_sup3_point_sampling,
    figure_sup4_ct_only,
    table_sup1_overview,
    figure_dev1_box_point_time,
    figure_dev2_best_config_time,
]


def main() -> None:
    for module in FIGURES:
        paths = module.create(INPUT_DIR, OUTPUT_DIR)
        print(f"Wrote {paths.png.parent}")


if __name__ == "__main__":
    main()
