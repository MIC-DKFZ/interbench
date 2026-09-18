"""Render every paper figure.

    python main.py

Each figure writes png, svg and pdf plus its tables into its own folder under
OUTPUT_DIR. See README.md for the layout and HANDOVER.md for how to add another.
"""

from __future__ import annotations

from config import INPUT_DIR, OUTPUT_DIR
import figure2_quantitative
import figure3_annotation_time
import figure_sup1_costs
import figure_sup2_sensitivity

FIGURES = [
    figure2_quantitative,
    figure3_annotation_time,
    figure_sup1_costs,
    figure_sup2_sensitivity,
]


def main() -> None:
    for module in FIGURES:
        paths = module.create(INPUT_DIR, OUTPUT_DIR)
        print(f"Wrote {paths.png.parent}")


if __name__ == "__main__":
    main()
