"""Strategy registry and lookup."""

from __future__ import annotations

from interbench.strategies.base import PromptStrategy, InteractivePromptStrategy

INTERACTIVE_STRATEGIES: dict[str, type[PromptStrategy]] = {}
STATIC_STRATEGIES: dict[str, type[PromptStrategy]] = {}
STRATEGY_REGISTRY: dict[str, type[PromptStrategy]] = {}


def register_static_strategy(cls: type[PromptStrategy]) -> type[PromptStrategy]:
    if issubclass(cls, InteractivePromptStrategy):
        raise TypeError(f"{cls.__name__} is interactive, use @register_interactive_strategy")
    STATIC_STRATEGIES[cls.name] = cls
    STRATEGY_REGISTRY[cls.name] = cls
    return cls


def register_interactive_strategy(
    cls: type[InteractivePromptStrategy],
) -> type[InteractivePromptStrategy]:
    if not issubclass(cls, InteractivePromptStrategy):
        raise TypeError(f"{cls.__name__} is not interactive, use @register_static_strategy")
    INTERACTIVE_STRATEGIES[cls.name] = cls
    STRATEGY_REGISTRY[cls.name] = cls
    return cls


def get_strategy(name: str) -> PromptStrategy:
    """Instantiate a prompt strategy by name.

    Importing ``interbench.strategies`` (which this module belongs to) imports every strategy module, and each
    registers its classes on import.
    """
    if name not in STRATEGY_REGISTRY:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name]()
