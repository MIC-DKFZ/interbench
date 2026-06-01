"""Backward-compatible re-export for strategy APIs.

Use ``interbench.strategies`` for new imports.
"""

from interbench.strategies.base import PromptStrategy
from interbench.strategies.points import *  # noqa: F401,F403
from interbench.strategies.points_perturbed import *  # noqa: F401,F403
from interbench.strategies.boxes import *  # noqa: F401,F403
from interbench.strategies.boxes_perturbed import *  # noqa: F401,F403
from interbench.strategies.interactive import *  # noqa: F401,F403
from interbench.strategies.registry import STRATEGY_REGISTRY, get_strategy
