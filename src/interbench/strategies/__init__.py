"""Public strategy API."""

from interbench.strategies.base import PromptStrategy

from interbench.strategies.interactive import InteractivePointStrategy
from interbench.strategies.registry import STRATEGY_REGISTRY, get_strategy

__all__ = [
    "PromptStrategy",
    "InteractivePointStrategy",
    "STRATEGY_REGISTRY",
    "get_strategy",
]
