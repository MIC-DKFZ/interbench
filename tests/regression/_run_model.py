"""Run one model on the phantom with a reduced number of correction steps (helper of test_models_gpu.py).

Runs in its own process, as a benchmark job does, so every model starts with a fresh CUDA context.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import interbench.runner as runner  # noqa: E402
from interbench.config import BenchmarkConfig, DatasetConfig  # noqa: E402
from interbench.strategies import get_strategy as _get_strategy  # noqa: E402

from phantom import DATASET_ID, LARGE_DATASET_ID  # noqa: E402

# the GPU tests use the organ and the lesion only (fast); vessel and nodules are covered by the CPU tests
EXCLUDED_LABELS = {DATASET_ID: [0, 3, 4, 5], LARGE_DATASET_ID: [0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--strategies", nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--dataset", type=int, default=DATASET_ID)
    args = parser.parse_args()

    def get_strategy(name):
        strategy = _get_strategy(name)
        if strategy.is_interactive:
            strategy.n_steps = args.steps
        return strategy

    runner.get_strategy = get_strategy
    runner.SETTLE_BEFORE_TIMING_S = 0.0  # timing is not checked here
    cfg = BenchmarkConfig(
        seeds=[42],
        models=[args.model],
        datasets=[DatasetConfig(identifier=args.dataset, excluded_labels=EXCLUDED_LABELS[args.dataset])],
        prompt_strategies=args.strategies,
    )
    runner.run_benchmark(cfg, results_root=Path(args.results_dir), export_workers=0)


if __name__ == "__main__":
    main()
