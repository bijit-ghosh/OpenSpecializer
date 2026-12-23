"""Statistical power for paired (McNemar-style) comparisons.

A promotion gate that passes on an under-powered test split is luck, and one that blocks on it
is uninformative. Using the normal approximation for McNemar's test (Connor, 1987)::

    n = ( z_{1-a/2} sqrt(psi) + z_{power} sqrt(psi - d^2) )^2 / d^2

where ``d`` is the minimum effect (difference in accuracy) and ``psi`` the expected
proportion of discordant pairs (examples where exactly one model is correct).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

_N = NormalDist()


def _check(effect: float, discordance: float, alpha: float) -> float:
    if not 0 < effect < 1:
        raise ValueError("effect must lie in (0, 1)")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if not 0 <= discordance <= 1:
        raise ValueError("discordance must lie in [0, 1]")
    # The discordant share can never be below the effect itself.
    return max(discordance, effect)


def mcnemar_power(n: int, effect: float, discordance: float, alpha: float = 0.05) -> float:
    """Approximate power of a two-sided McNemar test with ``n`` paired examples."""
    psi = _check(effect, discordance, alpha)
    if n <= 0:
        return 0.0
    z_a = _N.inv_cdf(1 - alpha / 2)
    denom = math.sqrt(max(psi - effect**2, 1e-12))
    return float(_N.cdf((effect * math.sqrt(n) - z_a * math.sqrt(psi)) / denom))


def mcnemar_sample_size(effect: float, discordance: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Paired examples needed to detect ``effect`` with the given power."""
    psi = _check(effect, discordance, alpha)
    if not 0 < power < 1:
        raise ValueError("power must lie in (0, 1)")
    z_a = _N.inv_cdf(1 - alpha / 2)
    z_b = _N.inv_cdf(power)
    n = (z_a * math.sqrt(psi) + z_b * math.sqrt(max(psi - effect**2, 0.0))) ** 2 / effect**2
    return math.ceil(n)


def minimum_detectable_effect(n: int, discordance: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest accuracy difference detectable with ``power`` at this ``n`` (bisection)."""
    if n <= 0:
        return 1.0
    lo, hi = 1e-6, max(min(discordance, 0.999), 1e-3)
    if mcnemar_power(n, hi, discordance, alpha) < power:
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        if mcnemar_power(n, mid, discordance, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


@dataclass(frozen=True)
class PowerReport:
    n: int
    effect: float
    discordance: float
    alpha: float
    power: float
    required_n: int
    target_power: float
    minimum_detectable_effect: float

    @property
    def adequate(self) -> bool:
        return self.power >= self.target_power


def power_report(
    champion_correct: list[float] | tuple[float, ...],
    candidate_correct: list[float] | tuple[float, ...],
    *,
    effect: float,
    alpha: float,
    target_power: float,
) -> PowerReport:
    """Power of the *actual* test split to detect the pre-registered minimum effect.

    The discordance is estimated from the observed paired outcomes, i.e. how often the two
    models disagree on correctness.
    """
    n = len(champion_correct)
    disc = (
        sum((a >= 0.5) != (b >= 0.5) for a, b in zip(champion_correct, candidate_correct, strict=True)) / n
        if n
        else 0.0
    )
    eff = max(effect, 1e-3)
    return PowerReport(
        n=n,
        effect=eff,
        discordance=disc,
        alpha=alpha,
        power=mcnemar_power(n, eff, disc, alpha),
        required_n=mcnemar_sample_size(eff, disc, alpha, target_power),
        target_power=target_power,
        minimum_detectable_effect=minimum_detectable_effect(n, disc, alpha, target_power),
    )
