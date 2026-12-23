"""The single drift-alarm rule, shared by the monitor agent (to halt a canary ramp early) and
the Auditor (to judge the monitor gate), so the two can never disagree about what drift is."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from openspecializer.core.schemas import MonitorConfig

DRIFT_TESTS = 3  # accuracy drop, confidence PSI, input OOV rate


def drift_alarms(window: Mapping[str, Any], m: MonitorConfig, *, n_windows: int = 1) -> dict[str, bool]:
    """Which drift signals fire for one monitoring window.

    A signal fires only when it is both material (beyond its tolerance) and significant.
    Bonferroni over the three tests and over every ramp window keeps the family-wise false
    rollback rate <= ``m.alpha``.
    """
    a = m.alpha / (DRIFT_TESTS * max(1, n_windows))
    return {
        "accuracy": window["accuracy_drop"] > m.max_accuracy_drop and window["accuracy_drop_p_value"] < a,
        "confidence": window["confidence_psi"] > m.max_psi and window["confidence_psi_p_value"] < a,
        "input": window["oov_rate_increase"] > m.max_oov_increase and window["oov_rate_p_value"] < a,
    }
