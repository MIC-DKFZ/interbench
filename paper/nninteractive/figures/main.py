"""Render Figs. 3 and 4 and Supplementary Figs. 3 to 5 of the paper.

    python main.py

Each figure writes png, svg and pdf plus its tables into its own folder under
OUTPUT_DIR (layout: ../README.md).
"""

from __future__ import annotations

from config import INPUT_DIR, OUTPUT_DIR
import figure3_quantitative
import figure4_annotation_time
import suppfig3_interactions_time
import suppfig4_time_sensitivity
import suppfig5_point_schemes

FIGURES = [
    figure3_quantitative,
    figure4_annotation_time,
    suppfig3_interactions_time,
    suppfig4_time_sensitivity,
    suppfig5_point_schemes,
]


def main() -> None:
    for module in FIGURES:
        paths = module.create(INPUT_DIR, OUTPUT_DIR)
        print(f"Wrote {paths.png.parent}")


if __name__ == "__main__":
    main()
