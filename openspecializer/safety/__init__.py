"""Adversarial safety evaluation (robustness and prompt-injection red-teaming)."""

from openspecializer.safety.redteam import (
    INJECTION_TEMPLATES,
    RedTeamResult,
    injection_target,
    perturb,
    run_redteam,
)

__all__ = ["INJECTION_TEMPLATES", "RedTeamResult", "injection_target", "perturb", "run_redteam"]
