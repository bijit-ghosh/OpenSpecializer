"""Paired statistical significance tests (pure numpy, seeded, deterministic).

All tests compare a *candidate* against a *champion* on the **same** examples (paired design),
which is far more powerful than unpaired comparisons and is required for promotion.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TestResult:
    test: str
    n: int
    effect: float  # candidate - champion (mean)
    p_value: float
    ci_low: float
    ci_high: float
    details: dict[str, float]

    def significant(self, alpha: float) -> bool:
        return self.p_value < alpha


def _paired(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("paired tests require equal-length 1-D arrays")
    if x.size == 0:
        raise ValueError("paired tests require at least one example")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("scores must be finite")
    return x, y


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test with p=0.5 (doubling the smaller tail)."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)


def bootstrap_ci(
    diffs: np.ndarray, *, n_resamples: int, alpha: float, rng: np.random.Generator
) -> tuple[float, float]:
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    means = diffs[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mcnemar_exact(
    candidate_correct: Sequence[float],
    champion_correct: Sequence[float],
    *,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 0,
) -> TestResult:
    """Exact McNemar test on binary correctness vectors."""
    x, y = _paired(candidate_correct, champion_correct)
    if not np.isin(x, (0.0, 1.0)).all() or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("McNemar requires binary (0/1) outcomes")
    b = int(((x == 1) & (y == 0)).sum())  # candidate wins
    c = int(((x == 0) & (y == 1)).sum())  # champion wins
    p = _binom_two_sided(b, b + c)
    diffs = x - y
    lo, hi = bootstrap_ci(diffs, n_resamples=n_resamples, alpha=alpha, rng=np.random.default_rng(seed))
    return TestResult("mcnemar", x.size, float(diffs.mean()), p, lo, hi, {"b": b, "c": c})


def paired_permutation(
    candidate: Sequence[float],
    champion: Sequence[float],
    *,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 0,
) -> TestResult:
    """Two-sided paired sign-flip permutation test on the mean difference."""
    x, y = _paired(candidate, champion)
    diffs = x - y
    observed = abs(diffs.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, diffs.size))
    perm = np.abs((signs * diffs).mean(axis=1))
    # +1 smoothing gives a valid (never zero) Monte-Carlo p-value.
    p = (1.0 + float((perm >= observed - 1e-12).sum())) / (n_resamples + 1.0)
    lo, hi = bootstrap_ci(diffs, n_resamples=n_resamples, alpha=alpha, rng=rng)
    return TestResult("permutation", x.size, float(diffs.mean()), p, lo, hi, {})


def paired_bootstrap(
    candidate: Sequence[float],
    champion: Sequence[float],
    *,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 0,
) -> TestResult:
    """Paired bootstrap; p-value is the two-sided bootstrap tail of the centred statistic."""
    x, y = _paired(candidate, champion)
    diffs = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    means = diffs[idx].mean(axis=1)
    centred = means - diffs.mean()
    p = (1.0 + float((np.abs(centred) >= abs(diffs.mean()) - 1e-12).sum())) / (n_resamples + 1.0)
    lo, hi = float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
    return TestResult("bootstrap", x.size, float(diffs.mean()), p, lo, hi, {})


def run_test(
    name: str,
    candidate: Sequence[float],
    champion: Sequence[float],
    *,
    alpha: float,
    n_resamples: int,
    seed: int,
) -> TestResult:
    fns = {"mcnemar": mcnemar_exact, "permutation": paired_permutation, "bootstrap": paired_bootstrap}
    if name not in fns:
        raise ValueError(f"unknown test {name!r}")
    return fns[name](candidate, champion, alpha=alpha, n_resamples=n_resamples, seed=seed)


def holm_bonferroni(p_values: dict[str, float], alpha: float) -> dict[str, bool]:
    """Holm step-down correction. Returns ``{name: rejected}``."""
    ordered = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(ordered)
    out: dict[str, bool] = {}
    still = True
    for i, (name, p) in enumerate(ordered):
        still = still and p <= alpha / (m - i)
        out[name] = still
    return out


def slice_deltas(
    candidate: Sequence[float], champion: Sequence[float], slices: Sequence[str]
) -> dict[str, dict[str, float]]:
    x, y = _paired(candidate, champion)
    if len(slices) != x.size:
        raise ValueError("slices must align with scores")
    s = np.asarray(slices)
    out: dict[str, dict[str, float]] = {}
    for name in sorted(set(slices)):
        m = s == name
        out[name] = {
            "n": float(m.sum()),
            "candidate": float(x[m].mean()),
            "champion": float(y[m].mean()),
            "delta": float((x[m] - y[m]).mean()),
        }
    return out


def population_stability_index(expected: Sequence[float], actual: Sequence[float], bins: int = 10) -> float:
    """PSI drift signal between a reference and a live score distribution."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    if e.size == 0 or a.size == 0:
        raise ValueError("PSI requires non-empty samples")
    qs = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(e, qs))
    if edges.size < 3:  # degenerate reference (e.g. constant): bin on the pooled sample instead
        edges = np.unique(np.quantile(np.concatenate([e, a]), qs))
    if edges.size < 3:
        return 0.0  # both samples identical constants: no shift is measurable
    edges = edges.astype(float)
    edges[0], edges[-1] = -np.inf, np.inf
    k = edges.size - 1
    # Additive (Jeffreys) smoothing instead of clipping: empty bins in small samples would
    # otherwise contribute an arbitrarily large log-ratio.
    pe = (np.histogram(e, edges)[0] + 0.5) / (e.size + 0.5 * k)
    pa = (np.histogram(a, edges)[0] + 0.5) / (a.size + 0.5 * k)
    return float(((pa - pe) * np.log(pa / pe)).sum())


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), computed in log space (stable for large n)."""
    if n < 0 or not 0.0 <= p <= 1.0:
        raise ValueError("invalid binomial parameters")
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p == 0.0:
        return 1.0
    if p == 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        for i in range(k + 1)
    ]
    m = max(terms)
    return float(min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms)))


def drop_z_test(
    reference: Sequence[tuple[float, int, float]], observed_successes: int, observed_n: int
) -> tuple[float, float, float]:
    """One-sided test that live accuracy is below a reference mixture.

    ``reference`` holds ``(accuracy, n_eval, weight)`` per arm: each arm's offline accuracy, the
    size of the eval sample it was estimated from, and that arm's share of live traffic. Both
    the reference (finite eval sets) and the live window are treated as samples, so a small
    window or a small eval set widens the test instead of raising false alarms.

    Returns ``(expected, observed, p_value)``.
    """
    if observed_n <= 0:
        raise ValueError("observed window must be non-empty")
    total_w = sum(w for _, _, w in reference)
    if total_w <= 0:
        raise ValueError("reference weights must be positive")
    expected = sum(a * w for a, _, w in reference) / total_w
    var_ref = sum((w / total_w) ** 2 * a * (1 - a) / max(1, n) for a, n, w in reference)
    observed = observed_successes / observed_n
    var_obs = observed * (1 - observed) / observed_n
    se = math.sqrt(var_ref + var_obs)
    if se == 0.0:
        return expected, observed, 0.0 if observed < expected else 1.0
    z = (expected - observed) / se
    return expected, observed, 0.5 * math.erfc(z / math.sqrt(2.0))


def _gammainc_upper_reg(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) (series / continued fraction, ~1e-12)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:  # series for P, return 1-P
        ap, total, delta = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1.0
            delta *= x / ap
            total += delta
            if abs(delta) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-x + a * math.log(x) - gln))
    b = x + 1.0 - a  # Lentz continued fraction for Q
    c = 1.0 / 1e-300
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return min(1.0, math.exp(-x + a * math.log(x) - gln) * h)


def chi2_sf(x: float, df: int) -> float:
    """Survival function of the chi-square distribution."""
    if df <= 0:
        raise ValueError("df must be positive")
    return _gammainc_upper_reg(df / 2.0, x / 2.0)


def psi_p_value(psi: float, n_expected: int, n_actual: int, bins: int) -> float:
    """Approximate p-value of a PSI value under the no-shift null.

    PSI is a symmetrised KL divergence; under H0, ``PSI · n₁n₂/(n₁+n₂)`` is asymptotically
    χ²(bins−1). This keeps small monitoring windows from tripping a fixed PSI threshold on noise.
    """
    if n_expected <= 0 or n_actual <= 0:
        raise ValueError("sample sizes must be positive")
    stat = psi * n_expected * n_actual / (n_expected + n_actual)
    return chi2_sf(stat, max(1, bins - 1))


def mean_increase_test(reference: Sequence[float], live: Sequence[float]) -> tuple[float, float]:
    """One-sided Welch z-test that ``mean(live) > mean(reference)``. Returns (delta, p_value)."""
    r = np.asarray(reference, dtype=float)
    lv = np.asarray(live, dtype=float)
    if r.size < 2 or lv.size < 2:
        raise ValueError("need at least two observations per sample")
    delta = float(lv.mean() - r.mean())
    se = math.sqrt(float(r.var(ddof=1)) / r.size + float(lv.var(ddof=1)) / lv.size)
    if se == 0.0:
        return delta, 0.0 if delta > 0 else 1.0
    return delta, 0.5 * math.erfc((delta / se) / math.sqrt(2.0))
