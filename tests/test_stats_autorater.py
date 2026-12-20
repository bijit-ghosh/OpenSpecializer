import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from openspecializer.evaluation.autorater import AnchorItem, calibrate, cohens_kappa
from openspecializer.evaluation.stats import (
    binom_cdf,
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap,
    paired_permutation,
    population_stability_index,
    run_test,
    slice_deltas,
)


def test_mcnemar_exact_known_value():
    # b=10 candidate wins, c=2 champion wins -> two-sided exact p = 0.0386
    cand = [1] * 10 + [0] * 2 + [1] * 20
    champ = [0] * 10 + [1] * 2 + [1] * 20
    r = mcnemar_exact(cand, champ, seed=1)
    assert r.details == {"b": 10, "c": 2}
    assert math.isclose(r.p_value, 0.03857421875, rel_tol=1e-9)
    assert r.significant(0.05) and r.ci_low <= r.effect <= r.ci_high


def test_mcnemar_rejects_non_binary_and_no_discordance():
    with pytest.raises(ValueError):
        mcnemar_exact([0.5], [1])
    assert mcnemar_exact([1, 1], [1, 1]).p_value == 1.0


def test_permutation_and_bootstrap_detect_large_effect_and_null():
    rng = np.random.default_rng(0)
    base = rng.random(200)
    strong = paired_permutation(base + 0.2, base, seed=1)
    assert strong.p_value < 0.01
    null = paired_bootstrap(base, base + rng.normal(0, 1e-3, 200), seed=1)
    assert null.p_value > 0.05
    assert paired_bootstrap(base + 0.2, base, seed=1).p_value < 0.01


def test_tests_are_seeded_deterministic():
    a = [1, 0, 1, 1, 0, 1] * 10
    b = [0, 0, 1, 0, 0, 1] * 10
    for name in ("mcnemar", "permutation", "bootstrap"):
        assert run_test(name, a, b, alpha=0.05, n_resamples=500, seed=3) == run_test(
            name, a, b, alpha=0.05, n_resamples=500, seed=3
        )
    with pytest.raises(ValueError):
        run_test("ttest", a, b, alpha=0.05, n_resamples=500, seed=3)


@pytest.mark.parametrize("a,b", [([], []), ([1, 2], [1]), ([float("nan")], [1.0])])
def test_paired_input_validation(a, b):
    with pytest.raises(ValueError):
        paired_permutation(a, b)


def test_holm():
    out = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03}, 0.05)
    assert out == {"a": True, "c": False, "b": False}
    assert holm_bonferroni({"a": 0.001, "b": 0.02}, 0.05) == {"a": True, "b": True}


def test_slice_deltas():
    d = slice_deltas([1, 0, 1, 1], [0, 0, 1, 0], ["x", "x", "y", "y"])
    assert d["x"]["delta"] == 0.5 and d["y"]["delta"] == 0.5
    with pytest.raises(ValueError):
        slice_deltas([1], [1], ["a", "b"])


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    assert population_stability_index(a, rng.normal(0, 1, 2000)) < 0.05
    assert population_stability_index(a, rng.normal(1.5, 1, 2000)) > 0.5
    assert population_stability_index([1.0] * 10, [1.0] * 10) < 1e-6
    with pytest.raises(ValueError):
        population_stability_index([], [1])


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 60), st.integers(1, 60), st.floats(0.01, 0.99))
def test_binom_cdf_matches_exact_sum(k, n, p):
    k = min(k, n)
    exact = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
    assert math.isclose(binom_cdf(k, n, p), min(1.0, exact), rel_tol=1e-7, abs_tol=1e-12)


def test_binom_edges():
    assert binom_cdf(-1, 5, 0.5) == 0.0
    assert binom_cdf(3, 10, 0.0) == 1.0
    assert binom_cdf(3, 10, 1.0) == 0.0
    with pytest.raises(ValueError):
        binom_cdf(1, 2, 1.5)


def test_kappa_known_values():
    assert cohens_kappa([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    # Classic 2x2 example: agreement 0.7, chance 0.5 -> kappa 0.4
    a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.4)
    assert cohens_kappa([1, 2, 3, 3], [1, 2, 3, 2], weights="quadratic") > cohens_kappa(
        [1, 2, 3, 3], [1, 2, 3, 2]
    )
    assert cohens_kappa([1, 2, 3, 3], [1, 2, 3, 1], weights="linear") < 1
    assert cohens_kappa([2, 2], [2, 2]) == 1.0
    with pytest.raises(ValueError):
        cohens_kappa([], [])
    with pytest.raises(ValueError):
        cohens_kappa([1, 2], [1, 2], weights="cubic")


def _anchors(n=40):
    items = []
    for i in range(n):
        score = 1 + i % 5
        items.append(AnchorItem(f"a{i}", "p", "x" * (10 + (i * 7) % 50), "y" * 20, score, i % 2))
    return items


def test_calibration_passes_for_faithful_judge():
    anchors = _anchors()
    lookup = {a.response_a: a.human_score_a for a in anchors}
    pref = {(a.response_a, a.response_b): a.human_preference for a in anchors}

    def prefer(prompt, first, second):
        if (first, second) in pref:
            return pref[(first, second)]
        return 1 - pref[(second, first)]

    rep = calibrate(
        anchors, lambda p, r: lookup[r], prefer, previous_scores=[a.human_score_a for a in anchors]
    )
    assert rep.passed and rep.kappa == pytest.approx(1.0) and abs(rep.position_bias) < 1e-9
    assert rep.preference_agreement == 1.0


def test_calibration_flags_position_and_verbosity_bias_and_drift():
    anchors = _anchors()
    rep = calibrate(
        anchors,
        lambda p, r: min(5, 1 + len(r) // 12),  # verbosity-driven judge
        lambda p, a, b: 0,  # always prefers first slot
        previous_scores=[1.0] * 40,
    )
    assert not rep.passed
    text = " ".join(rep.reasons)
    assert "position bias" in text and "kappa" in text and "drift" in text
    with pytest.raises(ValueError):
        calibrate([], lambda p, r: 1, lambda p, a, b: 0)


def test_chi2_sf_reference_values():
    from openspecializer.evaluation.stats import chi2_sf

    assert chi2_sf(3.841458820694124, 1) == pytest.approx(0.05, rel=1e-6)
    assert chi2_sf(13.276704135987622, 4) == pytest.approx(0.01, rel=1e-6)
    assert chi2_sf(0.5, 4) == pytest.approx(0.9735009788392561, rel=1e-9)
    assert chi2_sf(0.0, 3) == 1.0
    with pytest.raises(ValueError):
        chi2_sf(1.0, 0)


def test_psi_p_value_scales_with_sample_size():
    from openspecializer.evaluation.stats import psi_p_value

    assert psi_p_value(0.3, 20, 20, 5) > 0.05  # small windows: not significant
    assert psi_p_value(0.3, 2000, 2000, 5) < 1e-6
    with pytest.raises(ValueError):
        psi_p_value(0.1, 0, 10, 5)


def test_psi_is_robust_to_empty_bins_in_small_samples():
    rng = np.random.default_rng(1)
    ref = rng.random(200)
    # 5 live samples leave most bins empty; smoothing keeps PSI bounded instead of exploding.
    assert population_stability_index(ref, ref[:5], bins=5) < 1.0


def test_drop_z_test_power_and_calibration():
    from openspecializer.evaluation.stats import drop_z_test

    rng = np.random.default_rng(0)
    null_alarms = sum(
        drop_z_test([(rng.binomial(137, 0.9) / 137, 137, 1.0)], int(rng.binomial(89, 0.9)), 89)[2] < 0.01
        for _ in range(2000)
    )
    assert null_alarms / 2000 < 0.02
    e, o, p = drop_z_test([(0.95, 137, 0.95), (0.9, 137, 0.05)], 50, 89)
    assert e == pytest.approx(0.9475) and o == pytest.approx(50 / 89) and p < 1e-6
    assert drop_z_test([(1.0, 10, 1.0)], 10, 10)[2] == 1.0
    assert drop_z_test([(1.0, 10, 1.0)], 5, 5)[2] == 1.0
    with pytest.raises(ValueError):
        drop_z_test([(0.5, 10, 1.0)], 0, 0)
    with pytest.raises(ValueError):
        drop_z_test([(0.5, 10, 0.0)], 1, 2)


def test_mean_increase_test():
    from openspecializer.evaluation.stats import mean_increase_test

    d, p = mean_increase_test([0.0, 0.1, 0.0, 0.1], [0.9, 0.8, 0.9, 1.0])
    assert d > 0.7 and p < 1e-6
    assert mean_increase_test([0.1, 0.1], [0.1, 0.1]) == (0.0, 1.0)
    assert mean_increase_test([0.1, 0.1], [0.2, 0.2])[1] == 0.0
    with pytest.raises(ValueError):
        mean_increase_test([1.0], [1.0, 2.0])
