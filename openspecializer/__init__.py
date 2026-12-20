"""OpenSpecializer: deterministic, governed multi-agent model specialization engine."""

from openspecializer.core.errors import (
    BudgetExceededError,
    GateBlockedError,
    IntegrityError,
    InvalidTransitionError,
    OpenSpecializerError,
)
from openspecializer.core.states import State

__version__ = "0.1.0"

__all__ = [
    "BudgetExceededError",
    "GateBlockedError",
    "IntegrityError",
    "InvalidTransitionError",
    "OpenSpecializerError",
    "State",
    "__version__",
]
