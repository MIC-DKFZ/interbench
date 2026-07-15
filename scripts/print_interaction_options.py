#!/usr/bin/env python3
"""Print available interbench strategy options grouped by interaction type."""

from __future__ import annotations

from pathlib import Path
import sys


def _add_src_to_path() -> None:
    root = Path(__file__).resolve().parents[1]
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def _is_mixed_interaction(name: str) -> bool:
    """Return True for box+point combined interaction strategy names."""
    return (
        (name.startswith("box_") or name.startswith("boxes_"))
        and ("_point_" in name or "_points_" in name)
    )


def main() -> None:
    _add_src_to_path()

    from interbench.strategies.registry import STRATEGY_REGISTRY

    non_interactive: list[str] = []
    interactive_single: list[str] = []
    interactive_mixed: list[str] = []

    for strategy in STRATEGY_REGISTRY.values():
        name = strategy.name
        if not strategy.is_interactive:
            non_interactive.append(name)
            continue

        if _is_mixed_interaction(name):
            interactive_mixed.append(name)
        else:
            interactive_single.append(name)

    non_interactive.sort()
    interactive_single.sort()
    interactive_mixed.sort()

    print("[non_interactive]")
    for name in non_interactive:
        print(name)

    print()
    print("[interactive_single]")
    for name in interactive_single:
        print(name)

    print()
    print("[interactive_mixed]")
    for name in interactive_mixed:
        print(name)


if __name__ == "__main__":
    main()
