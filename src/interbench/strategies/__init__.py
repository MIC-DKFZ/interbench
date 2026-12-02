"""Public strategy API."""

from interbench.strategies.base import PromptStrategy, InteractivePromptStrategy
from interbench.strategies.boxes import *
from interbench.strategies.points import *
from interbench.strategies.points_interactive import *
from interbench.strategies.boxes_interactive import *
from interbench.strategies.boxes_interpolation import *
from interbench.strategies.boxes_points_interactive import *
from interbench.strategies.lasso import *
from interbench.strategies.lasso_interactive import *
from interbench.strategies.scribble import *
from interbench.strategies.scribble_interactive import *
from interbench.strategies.lasso_then_scribble_interactive import *
from interbench.strategies.random_interactive import *
from interbench.strategies.lasso_points_interactive import *
from interbench.strategies.points_pair_interactive import *
from interbench.strategies.registry import STRATEGY_REGISTRY, get_strategy

__all__ = [
    "PromptStrategy",
    "InteractivePromptStrategy",
    "STRATEGY_REGISTRY",
    "get_strategy",
]
