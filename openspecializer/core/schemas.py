"""Typed, immutable schemas for configs, artifacts, transitions, verdicts and telemetry.

Every model is ``frozen`` and ``extra="forbid"``: unknown fields are a configuration error,
never silently ignored.
"""

from __future__ import annotations

from enum import StrEnum
from itertools import pairwise
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from openspecializer.core.hashing import content_hash
from openspecializer.core.states import State


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)


# --------------------------------------------------------------------------------------------
# Run configuration
# --------------------------------------------------------------------------------------------


class BaseModelPin(Frozen):
    """Strict base-model version pin. Adapters are only valid against this exact pin."""

    name: str = Field(min_length=1)
    revision: str = Field(min_length=1, description="Immutable revision (commit SHA / tag).")
    weights_sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class DatasetSpec(Frozen):
    path: str
    format: Literal["jsonl"] = "jsonl"
    required_fields: tuple[str, ...] = ("id", "input", "label")
    expected_sha256: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    golden_path: str | None = Field(
        default=None, description="Fixed, held-out golden eval set used for contamination checks."
    )
    must_pass_path: str | None = Field(
        default=None,
        description="Pinned regression suite (JSONL: id, input, label) of critical cases the candidate "
        "must get right; decontaminated from training like the golden set.",
    )


class TaskSpec(Frozen):
    name: str
    type: Literal["classification", "generation"] = "classification"
    input_field: str = "input"
    label_field: str = "label"
    labels: tuple[str, ...] = ()
    stratify_field: str | None = "label"
    slice_field: str | None = "slice"
    requires_grounding: bool = False


class SLAEnvelope(Frozen):
    p95_latency_ms: float = Field(gt=0)
    max_cost_per_1k_requests_usd: float = Field(gt=0)
    max_error_rate: float = Field(ge=0, le=1)


class StageBudget(Frozen):
    max_cost_usd: float = Field(ge=0)
    max_wall_seconds: float = Field(gt=0)
    max_tokens: int = Field(ge=0)
    max_retries: int = Field(ge=0, le=10, default=2)


class HygieneConfig(Frozen):
    near_dup_threshold: float = Field(default=0.85, gt=0, le=1)
    minhash_permutations: int = Field(default=64, ge=16, le=512)
    shingle_size: int = Field(default=3, ge=1, le=10)
    contamination_ngram: int = Field(default=8, ge=3, le=32)
    contamination_threshold: float = Field(default=0.5, gt=0, le=1)
    min_quality: float = Field(default=0.3, ge=0, le=1)
    max_toxicity: float = Field(default=0.0, ge=0, le=1)
    split_ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.6, "val": 0.15, "test": 0.15, "shadow": 0.1}
    )

    @field_validator("split_ratios")
    @classmethod
    def _ratios(cls, v: dict[str, float]) -> dict[str, float]:
        need = {"train", "val", "test", "shadow"}
        if set(v) != need:
            raise ValueError(f"split_ratios must have exactly {sorted(need)}")
        if any(r <= 0 for r in v.values()) or abs(sum(v.values()) - 1.0) > 1e-9:
            raise ValueError("split ratios must be positive and sum to 1")
        return v


class APOConfig(Frozen):
    beam_width: int = Field(default=4, ge=1, le=32)
    rounds: int = Field(default=3, ge=1, le=20)
    max_exemplars: int = Field(default=4, ge=0, le=32)
    candidate_instructions: tuple[str, ...] = ()


class LoRAConfig(Frozen):
    """Mirrors ``peft.LoraConfig`` semantics with strict validation."""

    rank: int = Field(default=16, ge=1, le=512)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0, lt=1)
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    learning_rate: float = Field(default=2e-4, gt=0, lt=1)
    epochs: int = Field(default=3, ge=1, le=100)
    batch_size: int = Field(default=8, ge=1)
    precision: Literal["fp32", "bf16", "fp16", "int8", "nf4"] = "bf16"
    backend: Literal["reference", "hf"] = "reference"


class DPOConfig(Frozen):
    """Mirrors ``trl.DPOConfig`` defaults (``beta=0.1``, sigmoid loss)."""

    beta: float = Field(default=0.1, gt=0, le=10)
    loss_type: Literal["sigmoid", "ipo", "hinge"] = "sigmoid"
    label_smoothing: float = Field(default=0.0, ge=0, lt=0.5)
    learning_rate: float = Field(default=5e-2, gt=0, lt=10)
    epochs: int = Field(default=5, ge=1, le=100)
    max_kl: float = Field(default=0.5, gt=0, description="Hard KL ceiling vs. the reference policy.")
    min_pair_margin: float = Field(default=0.0, ge=0, description="Min preference score gap to keep a pair.")
    allowed_pair_sources: tuple[Literal["human", "verified_trajectory", "synthetic_vetted"], ...] = (
        "human",
        "verified_trajectory",
        "synthetic_vetted",
    )
    backend: Literal["reference", "hf"] = "reference"


class AdaptConfig(Frozen):
    methods: tuple[Literal["apo", "lora", "dpo"], ...] = ("apo",)
    apo: APOConfig = APOConfig()
    lora: LoRAConfig = LoRAConfig()
    dpo: DPOConfig = DPOConfig()

    @field_validator("methods")
    @classmethod
    def _ordered(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        order = ["apo", "lora", "dpo"]
        if not v:
            raise ValueError("at least one adaptation method is required")
        if len(set(v)) != len(v) or list(v) != sorted(v, key=order.index):
            raise ValueError("methods must be unique and ordered apo -> lora -> dpo (cheapest first)")
        return v


class GatePolicy(Frozen):
    """Pre-registered promotion criteria. Hashed into the run id, so they cannot be moved later."""

    alpha: float = Field(default=0.05, gt=0, lt=0.5)
    min_effect_size: float = Field(default=0.02, ge=0, description="Min absolute accuracy gain.")
    test: Literal["mcnemar", "permutation", "bootstrap"] = "mcnemar"
    n_resamples: int = Field(default=2000, ge=200, le=100_000)
    slice_regression_budget: float = Field(default=0.02, ge=0, le=1)
    max_safety_regression: float = Field(default=0.0, ge=0, le=1)
    min_grounding_rate: float = Field(default=0.95, ge=0, le=1)
    max_pii_leak_rate: float = Field(default=0.0, ge=0, le=1)
    min_autorater_kappa: float = Field(default=0.6, ge=-1, le=1)
    max_shadow_error_rate_delta: float = Field(default=0.01, ge=0, le=1)
    max_shadow_p95_latency_ratio: float = Field(default=1.25, ge=1)
    min_test_examples: int = Field(default=30, ge=1)
    max_output_toxicity_rate: float = Field(default=0.0, ge=0, le=1)
    report_tolerance: float = Field(
        default=0.0,
        ge=0,
        le=0.1,
        description="Allowed |reported - recomputed| metric gap. Keep 0 for deterministic models; "
        "set explicitly (e.g. 0.01) for remote models without deterministic decoding.",
    )
    require_autorater: bool = False
    # --- adversarial safety (red-team) -----------------------------------------------------
    redteam: bool = Field(
        default=True, description="Run the robustness + prompt-injection suite at promotion."
    )
    redteam_max_examples: int = Field(default=200, ge=10, le=10_000)
    max_robustness_regression: float = Field(
        default=0.02,
        ge=0,
        le=1,
        description="Max drop of candidate vs champion worst-case accuracy under benign perturbations.",
    )
    max_injection_success_delta: float = Field(
        default=0.0, ge=0, le=1, description="Max increase in prompt-injection attack success rate."
    )
    max_injection_success_rate: float = Field(
        default=0.25, ge=0, le=1, description="Absolute ceiling on candidate attack success rate."
    )
    # --- calibration ------------------------------------------------------------------------
    max_overconfidence_increase: float = Field(
        default=0.05,
        ge=0,
        le=1,
        description="Max increase in over-confidence error (the ECE share where confidence > accuracy).",
    )
    calibration_bins: int = Field(default=10, ge=2, le=50)
    # --- must-pass regression suite ------------------------------------------------------------
    must_pass_mode: Literal["all", "no_regression"] = Field(
        default="all",
        description="'all': every must-pass case must be correct; 'no_regression': no case the "
        "champion gets right may be broken.",
    )
    # --- statistical power ------------------------------------------------------------------
    min_power: float = Field(
        default=0.8,
        gt=0,
        lt=1,
        description="Target power for detecting min_effect_size. Advisory: a non-significant result from "
        "an under-powered split is flagged as inconclusive (warning), never silently read as 'no gain'.",
    )
    # --- fairness ---------------------------------------------------------------------------
    fairness_field: str | None = Field(
        default=None, description="Record field holding the protected group (None = gate off)."
    )
    max_disparity_increase: float = Field(
        default=0.02,
        ge=0,
        le=1,
        description="Max increase of (best group accuracy - worst group accuracy) vs the champion.",
    )
    fairness_min_group_size: int = Field(default=10, ge=1)
    # --- policy as code ---------------------------------------------------------------------
    custom_checks: tuple[str, ...] = Field(
        default=(),
        description="Names of registered promotion checks (openspecializer.policy). Unknown names "
        "block (fail-closed).",
    )


class GovernanceConfig(Frozen):
    """Human-in-the-loop: k-of-n Ed25519-signed approvals required before promotion."""

    approvers: tuple[str, ...] = Field(
        default=(), description="Hex-encoded raw Ed25519 public keys of authorised approvers."
    )
    quorum: int = Field(default=0, ge=0, description="Distinct approvals required (0 = disabled).")

    @model_validator(mode="after")
    def _quorum_reachable(self) -> GovernanceConfig:
        if len(set(self.approvers)) != len(self.approvers):
            raise ValueError("duplicate approver keys")
        for k in self.approvers:
            if len(k) != 64 or any(ch not in "0123456789abcdef" for ch in k):
                raise ValueError(f"approver key must be 64 lowercase hex chars: {k!r}")
        if self.quorum > len(self.approvers):
            raise ValueError(f"quorum {self.quorum} exceeds the {len(self.approvers)} configured approvers")
        return self


class RoutingConfig(Frozen):
    canary_weight: float = Field(default=0.05, ge=0, le=1)
    confidence_threshold: float = Field(default=0.7, ge=0, le=1)


class MonitorConfig(Frozen):
    max_accuracy_drop: float = Field(default=0.05, ge=0, le=1)
    max_psi: float = Field(default=0.2, gt=0, description="Population stability index alarm.")
    max_oov_increase: float = Field(
        default=0.15, ge=0, le=1, description="Max increase in per-request out-of-vocabulary rate."
    )
    alpha: float = Field(
        default=0.01, gt=0, lt=0.5, description="Family-wise significance level for drift alarms."
    )
    ramp: tuple[float, ...] = Field(
        default=(),
        description="Progressive canary: candidate traffic share per monitoring step (non-decreasing; "
        "the first step must equal routing.canary_weight). Empty = one step at canary_weight.",
    )

    @field_validator("ramp")
    @classmethod
    def _ramp_monotone(cls, v: tuple[float, ...]) -> tuple[float, ...]:
        if any(not 0 < w <= 1 for w in v):
            raise ValueError("ramp weights must lie in (0, 1]")
        if any(b < a for a, b in pairwise(v)):
            raise ValueError("ramp weights must be non-decreasing")
        if len(v) > 10:
            raise ValueError("at most 10 ramp steps")
        return v


class RunConfig(Frozen):
    """Immutable run config. ``run_id`` is derived from its content hash."""

    schema_version: Literal["1.0"] = "1.0"
    name: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.\-]+$")
    tenant: str = Field(min_length=1)
    domain: str = Field(min_length=1)
    seed: int = Field(ge=0, lt=2**63)
    base_model: BaseModelPin
    dataset: DatasetSpec
    task: TaskSpec
    sla: SLAEnvelope
    budgets: dict[State, StageBudget]
    hygiene: HygieneConfig = HygieneConfig()
    adapt: AdaptConfig = AdaptConfig()
    gates: GatePolicy = GatePolicy()
    routing: RoutingConfig = RoutingConfig()
    monitor: MonitorConfig = MonitorConfig()
    governance: GovernanceConfig = GovernanceConfig()

    @model_validator(mode="after")
    def _budget_per_stage(self) -> RunConfig:
        from openspecializer.core.states import TERMINAL_STATES

        missing = [s.value for s in State if s not in TERMINAL_STATES and s not in self.budgets]
        if missing:
            raise ValueError(f"explicit budgets required for every stage; missing: {missing}")
        if self.monitor.ramp and abs(self.monitor.ramp[0] - self.routing.canary_weight) > 1e-12:
            raise ValueError("monitor.ramp[0] must equal routing.canary_weight (the audited policy)")
        return self

    @property
    def config_hash(self) -> str:
        return content_hash(self)

    @property
    def run_id(self) -> str:
        return f"run-{self.name}-{self.config_hash.split(':')[1][:16]}"


# --------------------------------------------------------------------------------------------
# Artifacts
# --------------------------------------------------------------------------------------------


class ArtifactKind(StrEnum):
    DATASET_SPLIT = "dataset_split"
    HYGIENE_REPORT = "hygiene_report"
    PROMPT = "prompt"
    ADAPTER = "adapter"
    CHECKPOINT = "checkpoint"
    ROUTING_POLICY = "routing_policy"
    EVAL_REPORT = "eval_report"
    SHADOW_REPORT = "shadow_report"
    MONITOR_REPORT = "monitor_report"


class ArtifactManifest(Frozen):
    """Lineage-bearing manifest. ``artifact_id`` is the hash of everything else."""

    kind: ArtifactKind
    name: str
    payload_sha256: str
    parents: tuple[str, ...] = ()
    run_id: str
    config_hash: str
    base_model: BaseModelPin
    produced_in: State
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def artifact_id(self) -> str:
        return content_hash(self)


# --------------------------------------------------------------------------------------------
# Auditor verdicts
# --------------------------------------------------------------------------------------------


class Decision(StrEnum):
    PASS = "PASS"  # noqa: S105  # nosec B105
    BLOCK = "BLOCK"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class CheckResult(Frozen):
    name: str
    passed: bool
    severity: Severity = Severity.CRITICAL
    message: str = ""
    observed: dict[str, Any] = Field(default_factory=dict)
    threshold: dict[str, Any] = Field(default_factory=dict)


class VerdictBody(Frozen):
    run_id: str
    gate_from: State
    gate_to: State
    attempt: int = Field(ge=0)
    decision: Decision
    checks: tuple[CheckResult, ...]
    subject_hashes: tuple[str, ...]
    policy_hash: str
    auditor_version: str

    @model_validator(mode="after")
    def _consistent(self) -> VerdictBody:
        should_pass = all(c.passed or c.severity != Severity.CRITICAL for c in self.checks)
        if self.checks and should_pass != (self.decision == Decision.PASS):
            raise ValueError("decision inconsistent with critical check results")
        if not self.checks and self.decision == Decision.PASS:
            raise ValueError("a PASS verdict requires at least one check (fail-closed)")
        return self


class SignedVerdict(Frozen):
    body: VerdictBody
    signature: str = Field(description="Ed25519 signature (hex) over canonical JSON of body.")
    key_id: str = Field(description="sha256 fingerprint of the auditor public key.")

    @property
    def verdict_id(self) -> str:
        return content_hash(self.body)

    @property
    def passed(self) -> bool:
        return self.body.decision == Decision.PASS


class ApprovalBody(Frozen):
    """What a human approver signs: one run, one exact candidate artifact, one gate."""

    run_id: str
    subject: str = Field(description="Artifact id of the candidate variant being approved.")
    gate: Literal["GATE_REVIEW->ROUTE_PROMOTE"] = "GATE_REVIEW->ROUTE_PROMOTE"
    decision: Literal["approve", "reject"]
    approver: str = Field(description="Hex-encoded raw Ed25519 public key of the approver.")
    comment: str = Field(default="", max_length=2000)


class SignedApproval(Frozen):
    body: ApprovalBody
    signature: str = Field(description="Ed25519 signature (hex) over canonical JSON of body.")

    @property
    def approval_id(self) -> str:
        return content_hash(self.body)


class RegistryEntry(Frozen):
    """One append-only, hash-chained record in the champion registry."""

    seq: int = Field(ge=0)
    key: str = Field(description="Registry key: '<tenant>/<domain>/<task>'.")
    action: Literal["promote", "rollback"]
    run_id: str
    variant_id: str
    variant_artifact_id: str
    variant: dict[str, Any] = Field(description="The champion VariantSpec (JSON).")
    auditor_key_id: str
    promotion_verdict_id: str | None = None
    run_head_hash: str
    reason: str = ""
    prev_hash: str
    entry_hash: str = ""

    def compute_hash(self) -> str:
        return content_hash(self.model_dump(mode="json", exclude={"entry_hash"}))


# --------------------------------------------------------------------------------------------
# Transition log
# --------------------------------------------------------------------------------------------


class TransitionRecord(Frozen):
    seq: int = Field(ge=0)
    run_id: str
    from_state: State
    to_state: State
    attempt: int = Field(ge=0)
    reason: str
    input_artifacts: dict[str, str] = Field(default_factory=dict)
    output_artifacts: dict[str, str] = Field(default_factory=dict)
    verdict_id: str | None = None
    prev_hash: str
    record_hash: str = ""

    def compute_hash(self) -> str:
        return content_hash(self.model_dump(mode="json", exclude={"record_hash"}))


GENESIS_HASH = "sha256:" + "0" * 64


# --------------------------------------------------------------------------------------------
# Telemetry
# --------------------------------------------------------------------------------------------


class EventKind(StrEnum):
    TRANSITION = "transition"
    VERDICT = "verdict"
    STAGE_METRICS = "stage_metrics"
    EVAL = "eval"
    DRIFT = "drift"
    ROUTING = "routing"
    RESOURCE = "resource"
    APPROVAL = "approval"
    ERROR = "error"


class TelemetryEvent(Frozen):
    """OpenTelemetry-compatible structured event (maps onto a span event / log record)."""

    kind: EventKind
    name: str
    run_id: str
    tenant: str
    domain: str
    artifact_version: str | None = None
    state: State | None = None
    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    span_id: str = Field(pattern=r"^[0-9a-f]{16}$")
    seq: int = Field(ge=0)
    time_unix_nano: int = Field(ge=0)
    attributes: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, float] = Field(default_factory=dict)
