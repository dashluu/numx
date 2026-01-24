from collections.abc import Sequence

import numx.core
import numx.nn


class Optimizer:
    def __init__(self, lr: float) -> None:
        """Base optimizer"""

    def init_single(self, param: numx.nn.Parameter, state: numx.nn.ParameterState) -> None:
        """Initialize state for a single parameter"""

    def apply_single(self, param: numx.nn.Parameter, grad: numx.core.Array, state: numx.nn.ParameterState) -> None:
        """Update function for a single parameter"""

    def update(self, params: Sequence[numx.nn.Parameter], states: Sequence[numx.nn.ParameterState]) -> None:
        """Update module parameters"""

class SGD(Optimizer):
    def __init__(self, lr: float, momentum: float = 0.0, weight_decay: float = 0.0, dampening: float = 0.0, nesterov: bool = False) -> None:
        """Stochastic Gradient Descent optimizer"""
