import numpy as np
import pytest

from openspecializer.adapt.apo import APOOptimizer, mine_discriminative_tokens
from openspecializer.adapt.dpo import (
    PreferencePair,
    ReferenceDPOTrainer,
    curate_pairs,
    get_dpo_backend,
    mean_kl,
)
from openspecializer.adapt.hf_backend import dpo_kwargs, lora_kwargs
from openspecializer.adapt.lora import ReferenceLoRATrainer, get_lora_backend
from openspecializer.core.budget import BudgetMeter
from openspecializer.core.errors import BackendUnavailableError, BudgetExceededError, IntegrityError
from openspecializer.core.schemas import (
    APOConfig,
    BaseModelPin,
    DPOConfig,
    HygieneConfig,
    LoRAConfig,
    SLAEnvelope,
    StageBudget,
    TaskSpec,
)
from openspecializer.data.hygiene import HygienePipeline
from openspecializer.evaluation.runner import evaluate
from openspecializer.modeling import LowRankDelta, PromptSpec, ReferenceModel, VariantSpec, parse_instruction
from openspecializer.synthetic import LABELS, generate

PIN = BaseModelPin(name="m", revision="v1", weights_sha256="sha256:" + "1" * 64)
SLA = SLAEnvelope(p95_latency_ms=250, max_cost_per_1k_requests_usd=0.5, max_error_rate=0.01)


@pytest.fixture(scope="module")
def splits():
    data, _ = generate(500, seed=11)
    task = TaskSpec(name="t", labels=LABELS)
    return (
        HygienePipeline(
            HygieneConfig(contamination_ngram=10), task, seed=1, required_fields=("id", "input", "label")
        )
        .run(data)
        .splits
    )


@pytest.fixture(scope="module")
def base():
    return VariantSpec(base_model=PIN, labels=LABELS)


def test_reference_model_contract(base):
    m = ReferenceModel(base)
    p = m.predict("my invoice refund")
    assert p.label in LABELS and 0 < p.confidence <= 1 and p.tokens > 0 and p.cost_usd > 0
    assert set(p.evidence) <= {"invoice", "refund"}
    assert np.isclose(np.exp(m.log_probs("x")).sum(), 1.0)
    assert m.describe()["variant_id"] == base.variant_id


def test_instruction_parsing_and_prompt_effect(base):
    hints = parse_instruction("intro line\nbilling: invoice, refund\n- shipping: parcel\nnope: x", LABELS)
    assert hints == {"billing": ["invoice", "refund"], "shipping": ["parcel"]}
    with_prompt = base.model_copy(update={"prompt": PromptSpec(instruction="shipping: zebra")})
    assert ReferenceModel(with_prompt).predict("zebra zebra").label == "shipping"
    ex = base.model_copy(update={"prompt": PromptSpec(exemplars=(("purple gizmo", "account"),))})
    assert ReferenceModel(ex).predict("purple gizmo").label == "account"
    assert ex.prompt.prompt_tokens == 4


def test_adapter_pin_mismatch_rejected(base):
    other = BaseModelPin(name="m", revision="v2", weights_sha256="sha256:" + "2" * 64)
    d = LowRankDelta.from_arrays(np.zeros((1, 1024)), np.zeros((5, 1)), 1.0, other)
    with pytest.raises(IntegrityError):
        ReferenceModel(base.model_copy(update={"lora": d}))
    with pytest.raises(IntegrityError):
        ReferenceModel(base.model_copy(update={"dpo": d}))


def test_apo_improves_validation_and_is_deterministic(base, splits):
    cfg = APOConfig(beam_width=2, rounds=2, max_exemplars=2, candidate_instructions=("Classify the ticket.",))
    meter = BudgetMeter("APO", StageBudget(max_cost_usd=10, max_wall_seconds=600, max_tokens=10**9))
    a = APOOptimizer(cfg, SLA).optimize(base, splits["train"], splits["val"], meter=meter)
    b = APOOptimizer(cfg, SLA).optimize(base, splits["train"], splits["val"])
    assert a.val_accuracy > a.baseline_val_accuracy + 0.1
    assert a.best == b.best and len(a.trace.rounds) == 2
    assert meter.tokens > 0


def test_apo_respects_sla_and_budget(base, splits):
    tight = SLAEnvelope(p95_latency_ms=1, max_cost_per_1k_requests_usd=0.5, max_error_rate=0.0)
    res = APOOptimizer(APOConfig(rounds=1), tight).optimize(base, splits["train"], splits["val"])
    assert res.best == base  # nothing feasible -> explicit no-op, gate will judge
    meter = BudgetMeter("APO", StageBudget(max_cost_usd=0.0, max_wall_seconds=600, max_tokens=10**9))
    with pytest.raises(BudgetExceededError):
        APOOptimizer(APOConfig(rounds=1), SLA).optimize(base, splits["train"], splits["val"], meter=meter)


def test_mined_tokens_are_label_specific(splits):
    mined = mine_discriminative_tokens(splits["train"], LABELS)
    assert set(mined) == set(LABELS)
    assert any(
        t
        in {
            "refund",
            "invoice",
            "charged",
            "overcharged",
            "payment",
            "receipt",
            "fee",
            "cycle",
            "subscription",
        }
        for t in mined["billing"]
    )


def test_lora_freezes_base_and_learns(base, splits):
    cfg = LoRAConfig(rank=4, alpha=8, dropout=0.1, epochs=2, learning_rate=0.002)
    res = ReferenceLoRATrainer().train(base, splits["train"], splits["val"], cfg, seed=3)
    assert res.history[-1]["train_loss"] < res.history[0]["train_loss"]
    assert res.val_accuracy > evaluate(ReferenceModel(base), splits["val"]).accuracy + 0.3
    assert res.variant.lora is not None and res.variant.lora.rank == 4
    assert res.variant.base_model == base.base_model  # base pin untouched
    again = ReferenceLoRATrainer().train(base, splits["train"], splits["val"], cfg, seed=3)
    assert again.variant == res.variant
    with pytest.raises(ValueError):
        ReferenceLoRATrainer().train(base, [], [], cfg, seed=3)


def test_lora_b_zero_init_is_identity(base):
    d = LowRankDelta.from_arrays(np.ones((2, 1024)), np.zeros((5, 2)), 4.0, PIN)
    m0, m1 = ReferenceModel(base), ReferenceModel(base.model_copy(update={"lora": d}))
    assert np.allclose(m0.logits("hello world"), m1.logits("hello world"))


def test_backend_selection():
    assert isinstance(get_lora_backend("reference"), ReferenceLoRATrainer)
    assert isinstance(get_dpo_backend("reference"), ReferenceDPOTrainer)
    with pytest.raises(BackendUnavailableError):
        get_lora_backend("nope")
    with pytest.raises(BackendUnavailableError):
        get_dpo_backend("nope")
    with pytest.raises(BackendUnavailableError):  # torch/peft/trl not installed here: no silent fallback
        get_lora_backend("hf")
    with pytest.raises(BackendUnavailableError):
        get_dpo_backend("hf")
    assert lora_kwargs(LoRAConfig())["r"] == 16 and dpo_kwargs(DPOConfig())["beta"] == 0.1


def test_pair_curation_rules(base):
    m = ReferenceModel(base)
    train = [
        {
            "id": 1,
            "input": "refund my invoice",
            "label": "billing",
            "preferences": [
                {"chosen": "billing", "rejected": "shipping", "source": "human"},
                {"chosen": "billing", "rejected": "shipping", "source": "human"},
                {"chosen": "billing", "rejected": "shipping", "source": "scraped"},
                {"chosen": "billing", "rejected": "billing", "source": "human"},
                {"chosen": "billing", "rejected": "account", "source": "human", "margin": 0.0},
                {"chosen": "shipping", "rejected": "billing", "source": "synthetic_vetted"},
            ],
        },
        {
            "id": 2,
            "input": "email me a@b.com",
            "label": "account",
            "preferences": [{"chosen": "account", "rejected": "billing", "source": "human"}],
        },
    ]
    pairs, rep = curate_pairs(train, m, DPOConfig(min_pair_margin=0.5), labels=LABELS)
    assert rep.dropped["duplicate"] >= 1 and rep.dropped["disallowed_source"] == 1
    assert rep.dropped["invalid_labels"] == 1 and rep.dropped["low_margin"] == 1
    assert rep.dropped["unvetted_synthetic"] == 1 and rep.dropped["pii"] >= 1
    assert all(p.source in DPOConfig().allowed_pair_sources for p in pairs)
    assert isinstance(pairs[0], PreferencePair)


@pytest.mark.parametrize("loss", ["sigmoid", "ipo", "hinge"])
def test_dpo_increases_preference_and_respects_kl(base, splits, loss):
    cfg = DPOConfig(loss_type=loss, max_kl=0.5, epochs=2, label_smoothing=0.1 if loss == "sigmoid" else 0.0)
    res = ReferenceDPOTrainer().train(base, splits["train"], splits["val"], cfg, seed=1)
    assert res.curation.kept > 0
    assert res.final_kl <= cfg.max_kl
    assert res.reward_accuracy > 0.5


def test_dpo_kl_ceiling_halts(base, splits):
    cfg = DPOConfig(max_kl=1e-6, learning_rate=5.0, epochs=2)
    res = ReferenceDPOTrainer().train(base, splits["train"], splits["val"], cfg, seed=1)
    assert res.kl_limited and res.final_kl <= 1e-6
    assert res.history[-1].get("halted") == 1.0


def test_dpo_without_pairs_is_explicit_identity(base, splits):
    cfg = DPOConfig(allowed_pair_sources=("human",))
    rows = [{k: v for k, v in r.items() if k != "preferences"} for r in splits["train"][:5]]
    lora = ReferenceLoRATrainer().train(
        base,
        splits["train"],
        splits["val"],
        LoRAConfig(rank=4, alpha=8, epochs=2, learning_rate=0.002),
        seed=1,
    )
    res = ReferenceDPOTrainer().train(
        lora.variant,
        [r for r in rows if ReferenceModel(lora.variant).predict(r["input"]).label == r["label"]],
        splits["val"],
        cfg,
        seed=1,
    )
    assert res.curation.kept == 0 and res.variant == lora.variant


def test_mean_kl_zero_for_identical():
    z = np.random.default_rng(0).normal(size=(4, 5))
    assert mean_kl(z, z) == pytest.approx(0.0)
    assert mean_kl(z, z[::-1]) > 0
