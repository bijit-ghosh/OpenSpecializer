import pytest
from pydantic import ValidationError

from openspecializer.core.errors import RoutingError
from openspecializer.evaluation.shadow import run_shadow
from openspecializer.modeling import Prediction
from openspecializer.routing.router import Router, RouteTarget, RoutingPolicy, canary_bucket


class Fake:
    def __init__(self, vid, label="a", conf=0.9, error=None, latency=10.0, raise_exc=False):
        self.variant_id = vid
        self.label, self.conf, self.error, self.latency, self.raise_exc = (
            label,
            conf,
            error,
            latency,
            raise_exc,
        )
        self.calls = 0

    def predict(self, text):
        self.calls += 1
        if self.raise_exc:
            raise RuntimeError("boom")
        return Prediction(self.label, self.conf, (), self.label, self.latency, 5, 0.001, self.error)


def _policy(**kw):
    base = dict(
        version="v1",
        champion="small",
        candidate="big",
        canary_weight=0.3,
        confidence_threshold=0.5,
        sla_p95_latency_ms=500,
        sla_cost_per_1k_usd=1.0,
        targets=(
            RouteTarget(name="small", variant_id="s", p95_latency_ms=50, cost_per_1k_usd=0.1, order=0),
            RouteTarget(name="big", variant_id="b", p95_latency_ms=200, cost_per_1k_usd=0.5, order=1),
        ),
        fallbacks={"big": "small"},
    )
    base.update(kw)
    return RoutingPolicy(**base)


def test_policy_validation():
    with pytest.raises(ValidationError, match="unknown targets"):
        _policy(champion="ghost")
    with pytest.raises(ValidationError, match="cycle"):
        _policy(fallbacks={"big": "small", "small": "big"})
    with pytest.raises(ValidationError, match="requires a candidate"):
        _policy(candidate=None, fallbacks={})
    with pytest.raises(ValidationError, match="duplicate"):
        _policy(
            targets=(_policy().targets[0], _policy().targets[0]),
            candidate=None,
            canary_weight=0,
            fallbacks={},
        )


def test_canary_is_deterministic_and_proportional():
    router = Router(_policy(), {"small": Fake("s"), "big": Fake("b")})
    arms = [router.route(f"req{i}", "x").arm for i in range(2000)]
    share = arms.count("candidate") / len(arms)
    assert 0.25 < share < 0.35
    assert [router.route(f"req{i}", "x").arm for i in range(50)] == arms[:50]
    assert canary_bucket("a", "v1") != canary_bucket("a", "v2")


def test_kill_switch_pins_champion():
    router = Router(_policy(canary_weight=1.0), {"small": Fake("s"), "big": Fake("b")})
    assert router.route("r", "x").arm == "candidate"
    router.kill()
    d = router.route("r", "x")
    assert d.arm == "killed" and d.target == "small"


def test_confidence_escalation_and_exhaustion():
    router = Router(_policy(canary_weight=0.0), {"small": Fake("s", conf=0.2), "big": Fake("b", conf=0.3)})
    d = router.route("r", "x")
    assert d.escalations == ("small->big",) and d.target == "big"


def test_explicit_fallback_and_no_silent_fallback():
    router = Router(_policy(canary_weight=1.0), {"small": Fake("s"), "big": Fake("b", error="500")})
    d = router.route("r", "x")
    assert d.fallbacks_taken == ("big->small",) and d.target == "small"
    router = Router(_policy(canary_weight=0.0), {"small": Fake("s", error="500"), "big": Fake("b")})
    with pytest.raises(RoutingError, match="no fallback"):
        router.route("r", "x")


def test_sla_and_binding_enforced():
    with pytest.raises(RoutingError, match="no client"):
        Router(_policy(), {"small": Fake("s")})
    with pytest.raises(RoutingError, match="wrong variant"):
        Router(_policy(), {"small": Fake("s"), "big": Fake("zzz")})
    router = Router(
        _policy(sla_p95_latency_ms=100, canary_weight=1.0), {"small": Fake("s"), "big": Fake("b")}
    )
    with pytest.raises(RoutingError, match="not eligible"):
        router.route("r", "x")
    router = Router(
        _policy(
            targets=(
                RouteTarget(
                    name="small",
                    variant_id="s",
                    task_classes=("faq",),
                    p95_latency_ms=50,
                    cost_per_1k_usd=0.1,
                    order=0,
                ),
                RouteTarget(name="big", variant_id="b", p95_latency_ms=200, cost_per_1k_usd=0.5, order=1),
            ),
            canary_weight=0.0,
        ),
        {"small": Fake("s"), "big": Fake("b")},
        classify=lambda t: "faq" if "faq" in t else "other",
    )
    assert router.route("r", "faq question").target == "small"
    with pytest.raises(RoutingError):
        router.route("r", "billing question")
    router.set_policy(_policy(canary_weight=0.0))
    assert router.route("r", "x").target == "small"


def test_shadow_isolates_candidate_failures():
    traffic = [{"id": i, "input": "t", "label": "a"} for i in range(20)]
    champ, cand = Fake("s"), Fake("b", raise_exc=True)
    rep, served = run_shadow(champ, cand, traffic)
    assert len(served) == 20 and all(p.label == "a" for p in served)
    assert rep.candidate_error_rate == 1.0 and rep.champion_error_rate == 0.0
    assert rep.user_responses_from_champion and rep.agreement == 0.0
    assert rep.to_dict()["n"] == 20
    with pytest.raises(ValueError):
        run_shadow(champ, cand, [])


def test_shadow_metrics():
    traffic = [{"id": i, "input": "t", "label": "a"} for i in range(10)]
    rep, _ = run_shadow(Fake("s", latency=10), Fake("b", label="b", conf=0.4, latency=30), traffic)
    assert rep.candidate_p95_ms == 30 and rep.champion_accuracy == 1.0 and rep.candidate_accuracy == 0.0
    assert len(rep.edge_case_disagreements) == 10
