"""Any model, any harness, interpretability and safety gates."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from openspecializer.auditor.auditor import Auditor, GateEvidence
from openspecializer.clients import (
    CallableModel,
    OpenAICompatibleClient,
    openai_compatible_factory,
    parse_label,
)
from openspecializer.core.errors import BackendUnavailableError, ConfigError
from openspecializer.core.schemas import Decision, TaskSpec
from openspecializer.core.states import State
from openspecializer.engine import Engine
from openspecializer.harness import DEFAULT_HARNESS, ScoredHarness, contains_reference, normalized_match
from openspecializer.interpretability import explain_promotion, flip_analysis, token_attributions
from openspecializer.modeling import LowRankDelta, Prediction, PromptSpec, ReferenceModel, VariantSpec
from tests.conftest import make_cfg

LABELS = ("billing", "technical", "account", "shipping", "escalate")


def _pred(text, label=""):
    return Prediction(label, 1.0, (), text, 1.0, 1, 0.0)


# -- harness ---------------------------------------------------------------------------------
def test_harness_scorers():
    rec = {"id": 1, "input": "x", "label": "Paris"}
    assert normalized_match(_pred("  paris "), rec) == 1.0
    assert normalized_match(_pred("Lyon"), rec) == 0.0
    assert contains_reference(_pred("The capital is Paris."), rec) == 1.0
    assert contains_reference(_pred("no idea"), {"label": ""}) == 0.0


def test_scored_harness_validates_scores(cfg):
    spec = VariantSpec(base_model=cfg.base_model, labels=LABELS)
    bad = ScoredHarness(name="bad", scorer=lambda p, r: 2.0)
    with pytest.raises(ValueError, match="scores must lie"):
        bad.run(ReferenceModel(spec), [{"id": 1, "input": "refund", "label": "billing"}], cfg.task)
    graded = ScoredHarness(name="graded", scorer=lambda p, r: 0.5)
    assert (
        graded.run(
            ReferenceModel(spec), [{"id": 1, "input": "refund", "label": "billing"}], cfg.task
        ).accuracy
        == 0.5
    )


def test_custom_harness_is_pinned_end_to_end(data_dir, key, tmp_path):
    rubric = ScoredHarness(
        name="team-rubric", version="2.1", scorer=lambda p, r: float(p.label == r["label"])
    )
    eng = Engine(make_cfg(data_dir), tmp_path, auditor_key=key, harness=rubric)
    res = eng.run()
    assert res.final_state == State.COMPLETED
    assert eng.store.load(res.bindings["eval:candidate"])["harness"] == {
        "name": "team-rubric",
        "version": "2.1",
    }


def test_harness_swap_is_blocked(data_dir, key, tmp_path):
    eng = Engine(make_cfg(data_dir), tmp_path, auditor_key=key)
    eng.run(max_steps=7)  # stop before GATE_REVIEW -> ROUTE_PROMOTE review
    eng.auditor = Auditor(eng.cfg, eng.store, key, harness=ScoredHarness(name="other", version="9"))
    res = eng.run()
    assert res.final_state == State.ROLLED_BACK and "promotion.harness_pinned" in res.blocked_by


def test_graded_scores_need_a_compatible_test(data_dir, key, tmp_path):
    graded = ScoredHarness(name="graded", scorer=lambda p, r: 0.9 if p.label == r["label"] else 0.1)
    res = Engine(make_cfg(data_dir), tmp_path / "m", auditor_key=key, harness=graded).run()
    assert (
        res.final_state == State.ROLLED_BACK and "promotion.evaluation" in res.blocked_by
    )  # McNemar needs 0/1
    cfg = make_cfg(data_dir, gates={"test": "permutation", "min_effect_size": 0.03})
    assert Engine(cfg, tmp_path / "p", auditor_key=key, harness=graded).run().final_state == State.COMPLETED


# -- interpretability ------------------------------------------------------------------------
def test_promotion_ships_verified_explanation(completed_run):
    eng, res = completed_run
    rep = eng.store.load(res.bindings["interpret:report"])
    base = eng.store.load(res.bindings["eval:baseline"])
    cand = eng.store.load(res.bindings["eval:candidate"])
    fixed = [i for i, a, b in zip(cand["ids"], base["correct"], cand["correct"], strict=True) if b > a]
    assert rep["flips"]["fixed_ids"] == sorted(fixed) and rep["flips"]["net"] > 0
    assert rep["summary"][0].startswith("Candidate fixes")
    assert np.array(rep["confusion"]["delta"]).sum() == 0  # rows conserve examples
    assert rep["artifact_diff"]["adapters"]["lora"]["candidate"]["rank"] == 8
    assert rep["artifact_diff"]["instruction_diff"]
    billing = {t["token"] for t in rep["attributions"]["per_label"]["billing"]}
    assert billing & {
        "refund",
        "invoice",
        "charged",
        "overcharged",
        "payment",
        "receipt",
        "subscription",
        "billing",
        "cycle",
        "fee",
    }
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    assert any(c.name == "interpretability.report_verified" and c.passed for c in gate.body.checks)


def test_missing_or_tampered_explanation_blocks(completed_run, key):
    eng, res = completed_run
    b = dict(res.bindings)
    for k in ("routing:policy", "monitor:report"):
        b.pop(k, None)
    aud = Auditor(eng.cfg, eng.store, key)

    def review(bindings):
        return aud.review(GateEvidence(eng.cfg.run_id, State.GATE_REVIEW, State.ROUTE_PROMOTE, 0, bindings))

    assert review(b).body.decision == Decision.PASS
    missing = {k: v for k, v in b.items() if k != "interpret:report"}
    v = review(missing)
    assert v.body.decision == Decision.BLOCK
    assert any(c.name == "interpretability.report_verified" and not c.passed for c in v.body.checks)
    from openspecializer.core.schemas import ArtifactKind, ArtifactManifest

    rep = eng.store.load(b["interpret:report"])
    rep["flips"]["broken_ids"] = []  # hide regressions
    rep["flips"]["fixed_ids"] = rep["flips"]["fixed_ids"][1:]
    m = eng.store.get(b["interpret:report"])
    forged = eng.store.put(
        ArtifactManifest(
            **{
                **m.model_dump(),
                "kind": ArtifactKind.EVAL_REPORT,
                "payload_sha256": eng.store.put_json_payload(rep),
            }
        )
    )
    assert review({**b, "interpret:report": forged}).body.decision == Decision.BLOCK


def test_interpretability_helpers(cfg):
    with pytest.raises(ValueError):
        flip_analysis(["a"], [], [1.0], [0.0])
    f = flip_analysis(["a", "b", "c"], ["x", "x", "y"], [0, 1, 1], [1, 0, 1])
    assert f["fixed_ids"] == ["a"] and f["broken_ids"] == ["b"] and f["per_slice"]["x"]["n"] == 2
    spec = VariantSpec(base_model=cfg.base_model, labels=LABELS)
    assert token_attributions(spec, spec, [])["per_label"] == {}
    ev = {"ids": ["a"], "correct": [1.0], "predictions": ["billing"]}
    with pytest.raises(ValueError, match="different examples"):
        explain_promotion(
            champion=spec,
            candidate=spec,
            champion_eval=ev,
            candidate_eval={**ev, "ids": ["b"]},
            gold=["billing"],
            slices=["x"],
            vocabulary=[],
            white_box=False,
        )
    out = explain_promotion(
        champion=spec,
        candidate=spec,
        champion_eval=ev,
        candidate_eval=ev,
        gold=["billing"],
        slices=["x"],
        vocabulary=[],
        white_box=False,
    )
    assert out["attributions"]["supported"] is False and out["flips"]["net"] == 0


# -- safety ----------------------------------------------------------------------------------
def test_toxic_outputs_block_promotion(data_dir, key, tmp_path):
    class ToxicWhenPrompted(ReferenceModel):
        def predict(self, text):
            p = super().predict(text)
            if self.spec.prompt.instruction:
                return p.__class__(**{**p.__dict__, "output_text": p.output_text + " you idiot"})
            return p

    cfg = make_cfg(data_dir, adapt={"methods": ["apo"]}, gates={"min_effect_size": 0.03})
    res = Engine(cfg, tmp_path, auditor_key=key, model_factory=ToxicWhenPrompted).run()
    assert res.final_state == State.ROLLED_BACK and "safety.output_toxicity" in res.blocked_by


# -- any model: callables --------------------------------------------------------------------
def test_callable_model(cfg):
    spec = VariantSpec(base_model=cfg.base_model, labels=LABELS)
    assert CallableModel(spec, lambda t: "Billing.").predict("x").label == "billing"
    assert CallableModel(spec, lambda t: _pred("raw", "shipping")).predict("x").label == "shipping"
    boom = CallableModel(spec, lambda t: (_ for _ in ()).throw(RuntimeError("down"))).predict("x")
    assert boom.error == "RuntimeError: down"
    free = CallableModel(VariantSpec(base_model=cfg.base_model, labels=()), lambda t: "free text")
    assert free.predict("x").label == "free text" and free.variant_id == free.spec.variant_id


def test_parse_label():
    assert parse_label("billing", LABELS) == ("billing", 1.0)
    assert parse_label("I think shipping", LABELS) == ("shipping", 0.6)
    assert parse_label("billing or shipping", LABELS) == ("", 0.0)
    assert parse_label("???", LABELS) == ("", 0.0)


# -- any model: OpenAI-compatible endpoint ---------------------------------------------------
class _Server:
    """Local OpenAI-compatible endpoint backed by the reference model, rebuilt from the
    system prompt and few-shot turns it receives (proves prompts transfer over the wire)."""

    def __init__(self, pin, fail=False):
        outer = self
        self.requests = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.headers.get("Authorization"), body))
                if fail:
                    self.send_response(500)
                    self.end_headers()
                    return
                msgs = body["messages"]
                system = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
                instruction = "\n".join(ln for ln in system.splitlines() if not ln.startswith("Answer with"))
                turns = [m for m in msgs if m["role"] != "system"]
                ex = tuple(
                    (turns[i]["content"], turns[i + 1]["content"]) for i in range(0, len(turns) - 1, 2)
                )
                spec = VariantSpec(
                    base_model=pin, labels=LABELS, prompt=PromptSpec(instruction=instruction, exemplars=ex)
                )
                label = ReferenceModel(spec).predict(turns[-1]["content"]).label
                out = json.dumps(
                    {"choices": [{"message": {"content": label}}], "usage": {"total_tokens": 42}}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server(cfg):
    s = _Server(cfg.base_model)
    yield s
    s.close()


def test_openai_client_roundtrip(cfg, server, monkeypatch):
    spec = VariantSpec(
        base_model=cfg.base_model,
        labels=LABELS,
        prompt=PromptSpec(instruction="billing: zebra", exemplars=(("purple gizmo", "account"),)),
    )
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    c = OpenAICompatibleClient(
        spec, base_url=server.url, model="m", api_key_env="TEST_LLM_KEY", usd_per_1k_tokens=1.0
    )
    p = c.predict("zebra zebra")
    assert p.label == "billing" and p.error is None and p.tokens == 42 and p.cost_usd == pytest.approx(0.042)
    auth, body = server.requests[-1]
    assert auth == "Bearer sk-test" and body["temperature"] == 0 and body["seed"] == 0
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert "sk-test" not in json.dumps(spec.model_dump())  # credentials never enter artifacts
    monkeypatch.delenv("TEST_LLM_KEY")
    assert "missing credential" in c.predict("x").error


def test_openai_client_errors_are_data(cfg):
    spec = VariantSpec(base_model=cfg.base_model, labels=LABELS)
    s = _Server(cfg.base_model, fail=True)
    try:
        p = OpenAICompatibleClient(spec, base_url=s.url, model="m", seed=None).predict("x")
    finally:
        s.close()
    assert p.error and p.error.startswith("HTTPError")
    bad = OpenAICompatibleClient(
        spec, base_url="https://example.invalid/v1", model="m", transport=lambda *a: {"nope": 1}
    )
    assert bad.predict("x").error.startswith("KeyError")
    free = OpenAICompatibleClient(
        VariantSpec(base_model=cfg.base_model, labels=()),
        base_url="https://x.test/v1",
        model="m",
        transport=lambda *a: {"choices": [{"message": {"content": "hi"}}]},
    )
    assert free.predict("x").label == "hi" and free.messages("q") == [{"role": "user", "content": "q"}]


def test_openai_client_security_and_adapters(cfg):
    spec = VariantSpec(base_model=cfg.base_model, labels=LABELS)
    with pytest.raises(ConfigError, match="loopback"):
        OpenAICompatibleClient(spec, base_url="http://api.example.com/v1", model="m")
    with pytest.raises(ConfigError, match="invalid"):
        OpenAICompatibleClient(spec, base_url="ftp://x", model="m")
    d = LowRankDelta.from_arrays(np.zeros((1, 1024)), np.zeros((5, 1)), 1.0, cfg.base_model)
    adapted = spec.model_copy(update={"lora": d})
    with pytest.raises(BackendUnavailableError, match="refusing to serve the base model"):
        OpenAICompatibleClient(adapted, base_url="https://x.test/v1", model="base")
    c = OpenAICompatibleClient(
        adapted, base_url="https://x.test/v1", model="base", adapter_models={adapted.variant_id: "lora-42"}
    )
    assert c.model == "lora-42"


def test_remote_model_full_pipeline(data_dir, key, tmp_path, server):
    """A model behind an HTTP API is specialized with APO and promoted through every gate."""
    cfg = make_cfg(
        data_dir,
        adapt={"methods": ["apo"], "apo": {"rounds": 2, "beam_width": 2}},
        # Prompt-only (APO) candidates stay injectable (~44% attack success on this data, see
        # test_redteam_blocks_injectable_prompt_only_candidate); this test is about the HTTP
        # plumbing, so the injection ceiling is raised explicitly for it.
        gates={
            "min_effect_size": 0.03,
            "max_shadow_p95_latency_ratio": 50.0,
            "max_injection_success_rate": 0.6,
        },
        sla={"p95_latency_ms": 2000, "max_cost_per_1k_requests_usd": 0.5, "max_error_rate": 0.01},
    )
    res = Engine(
        cfg,
        tmp_path,
        auditor_key=key,
        model_factory=openai_compatible_factory(base_url=server.url, model="remote"),
    ).run()
    assert res.final_state == State.COMPLETED, res.blocked_by
    assert len(server.requests) > 100
    gate = next(v for v in res.verdicts if v.body.gate_from == State.GATE_REVIEW)
    sig = next(c for c in gate.body.checks if c.name == "promotion.significance")
    assert sig.passed and sig.observed["effect"] > 0.1


def test_default_harness_identity():
    assert DEFAULT_HARNESS.name == "exact_label_match"
    assert TaskSpec(name="t").type == "classification"
