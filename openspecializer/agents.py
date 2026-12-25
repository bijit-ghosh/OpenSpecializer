"""Stage agents. Each agent is least-privilege: it gets a :class:`StageContext` whose store
facade only permits writing artifacts stamped with the *current* state and run, and only
reads the bindings it is handed. Agents never see the auditor's signing key or the state
machine."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol

import numpy as np

from openspecializer.adapt.apo import APOOptimizer
from openspecializer.adapt.dpo import get_dpo_backend
from openspecializer.adapt.lora import get_lora_backend
from openspecializer.core.artifacts import ArtifactStore
from openspecializer.core.budget import BudgetMeter
from openspecializer.core.errors import DataContractError, IntegrityError
from openspecializer.core.hashing import derive_seed
from openspecializer.core.schemas import ArtifactKind, ArtifactManifest, EventKind, RunConfig
from openspecializer.core.states import State
from openspecializer.data.hygiene import HygienePipeline, load_jsonl
from openspecializer.data.text import tokenize
from openspecializer.evaluation.autorater import AnchorItem, PreferFn, ScoreFn, calibrate
from openspecializer.evaluation.runner import EvalResult
from openspecializer.evaluation.shadow import run_shadow
from openspecializer.evaluation.stats import (
    drop_z_test,
    mean_increase_test,
    population_stability_index,
    psi_p_value,
)
from openspecializer.harness import DEFAULT_HARNESS, EvalHarness, harness_identity
from openspecializer.interpretability import explain_promotion
from openspecializer.modeling import ModelClient, PromptSpec, ReferenceModel, VariantSpec
from openspecializer.routing.router import Router, RouteTarget, RoutingPolicy
from openspecializer.safety.redteam import redteam_pair
from openspecializer.telemetry.events import Telemetry


@dataclass
class StageContext:
    config: RunConfig
    state: State
    bindings: Mapping[str, str]
    meter: BudgetMeter
    telemetry: Telemetry
    model_factory: Callable[[VariantSpec], ModelClient]
    _store: ArtifactStore
    harness: EvalHarness = DEFAULT_HARNESS
    produced: dict[str, str] = field(default_factory=dict)

    def load(self, role: str) -> Any:
        if role not in self.bindings and role not in self.produced:
            raise KeyError(f"{self.state}: no binding for {role!r}")
        return self._store.load(self.produced.get(role) or self.bindings[role])

    def variant(self, role: str) -> VariantSpec:
        return VariantSpec.model_validate(self.load(role))

    def aid(self, role: str) -> str:
        return self.produced.get(role) or self.bindings[role]

    def put(
        self,
        role: str,
        kind: ArtifactKind,
        payload: Any,
        *,
        parents: tuple[str, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> str:
        cfg = self.config
        digest = self._store.put_json_payload(payload)
        manifest = ArtifactManifest(
            kind=kind,
            name=role,
            payload_sha256=digest,
            parents=tuple(sorted(set(parents))),
            run_id=cfg.run_id,
            config_hash=cfg.config_hash,
            base_model=cfg.base_model,
            produced_in=self.state,
            metadata=metadata or {},
        )
        aid = self._store.put(manifest)
        self.produced[role] = aid
        return aid


class Agent(Protocol):
    name: ClassVar[str]

    def run(self, ctx: StageContext) -> None: ...


def _eval_payload(
    res: EvalResult, variant_hash: str, split_hash: str, harness: EvalHarness
) -> dict[str, Any]:
    return {
        **res.summary(),
        "harness": harness_identity(harness),
        "predictions": list(res.predictions),
        "variant_hash": variant_hash,
        "split_hash": split_hash,
        "ids": list(res.ids),
        "correct": list(res.correct),
        "confidences": [round(c, 12) for c in res.confidences],
    }


class IngestAgent:
    name: ClassVar[str] = "ingest"

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir

    def _path(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else self.base_dir / path

    def run(self, ctx: StageContext) -> None:
        ds = ctx.config.dataset
        rows = load_jsonl(self._path(ds.path))
        ctx.meter.charge(tokens=0)
        ctx.put("dataset:raw", ArtifactKind.DATASET_SPLIT, rows, metadata={"source": ds.path, "n": len(rows)})
        if ds.golden_path:
            golden = load_jsonl(self._path(ds.golden_path))
            ctx.put("dataset:golden", ArtifactKind.DATASET_SPLIT, golden, metadata={"n": len(golden)})
        if ds.must_pass_path:
            suite = load_jsonl(self._path(ds.must_pass_path))
            t = ctx.config.task
            need = ("id", t.input_field, t.label_field)
            bad = [str(r.get("id", i)) for i, r in enumerate(suite) if any(k not in r for k in need)]
            if not suite or bad:
                raise DataContractError(f"must-pass suite is empty or malformed (records {bad[:5]})")
            ids = [str(r["id"]) for r in suite]
            if len(set(ids)) != len(ids):
                raise DataContractError("must-pass suite has duplicate ids")
            ctx.put("dataset:must_pass", ArtifactKind.DATASET_SPLIT, suite, metadata={"n": len(suite)})


class HygieneAgent:
    name: ClassVar[str] = "hygiene"

    def run(self, ctx: StageContext) -> None:
        cfg = ctx.config
        raw = ctx.load("dataset:raw")
        golden = ctx.load("dataset:golden") if "dataset:golden" in ctx.bindings else []
        # The must-pass suite is held out exactly like the golden set (never trained on).
        golden = golden + (ctx.load("dataset:must_pass") if "dataset:must_pass" in ctx.bindings else [])
        pipe = HygienePipeline(
            cfg.hygiene,
            cfg.task,
            seed=derive_seed(cfg.seed, "hygiene"),
            required_fields=cfg.dataset.required_fields,
        )
        result = pipe.run(raw, eval_sets=[r[cfg.task.input_field] for r in golden])
        parents = (ctx.aid("dataset:raw"),)
        for name, rows in result.splits.items():
            ctx.put(
                f"split:{name}", ArtifactKind.DATASET_SPLIT, rows, parents=parents, metadata={"n": len(rows)}
            )
        ctx.put("hygiene:report", ArtifactKind.HYGIENE_REPORT, result.report.to_dict(), parents=parents)
        if result.report.split_counts["train"] == 0:
            raise DataContractError("hygiene removed every training record")


class BaselineAgent:
    name: ClassVar[str] = "baseline"

    def __init__(self, champion: VariantSpec | None = None) -> None:
        self.champion = champion

    def run(self, ctx: StageContext) -> None:
        cfg = ctx.config
        champ = self.champion or VariantSpec(
            base_model=cfg.base_model, labels=cfg.task.labels, prompt=PromptSpec()
        )
        if champ.base_model != cfg.base_model:
            raise IntegrityError("champion variant is pinned to a different base model")
        vid = ctx.put("variant:champion", ArtifactKind.PROMPT, champ.model_dump(mode="json"))
        test = ctx.load("split:test")
        res = ctx.harness.run(ctx.model_factory(champ), test, cfg.task)
        ctx.meter.charge(cost_usd=float(sum(res.costs_usd)), tokens=int(sum(res.tokens)))
        ctx.put(
            "eval:baseline",
            ArtifactKind.EVAL_REPORT,
            _eval_payload(res, vid, ctx.aid("split:test"), ctx.harness),
            parents=(vid, ctx.aid("split:test")),
        )
        policy = _champion_only_policy(cfg, champ, res)
        ctx.put(
            "routing:champion_policy",
            ArtifactKind.ROUTING_POLICY,
            policy.model_dump(mode="json"),
            parents=(vid,),
        )
        ctx.telemetry.emit(
            kind=EventKind.EVAL,
            name="baseline_eval",
            state=ctx.state,
            artifact_version=vid,
            metrics={"accuracy": res.accuracy, "grounding_rate": res.grounding_rate},
        )


def _target(name: str, spec: VariantSpec, res: EvalResult, order: int) -> RouteTarget:
    return RouteTarget(
        name=name,
        variant_id=spec.variant_id,
        p95_latency_ms=max(1e-6, float(np.percentile(res.latencies_ms, 95))),
        cost_per_1k_usd=float(np.mean(res.costs_usd)) * 1000.0,
        order=order,
    )


def _champion_only_policy(cfg: RunConfig, champ: VariantSpec, res: EvalResult) -> RoutingPolicy:
    return RoutingPolicy(
        version=f"{cfg.run_id}:champion",
        champion="champion",
        sla_p95_latency_ms=cfg.sla.p95_latency_ms,
        sla_cost_per_1k_usd=cfg.sla.max_cost_per_1k_requests_usd,
        targets=(_target("champion", champ, res, 0),),
    )


class _AdaptBase:
    def _prev(self, ctx: StageContext) -> tuple[str, VariantSpec]:
        role = "variant:candidate" if "variant:candidate" in ctx.bindings else "variant:champion"
        return ctx.aid(role), ctx.variant(role)

    def _emit(self, ctx: StageContext, name: str, metrics: dict[str, float], vid: str) -> None:
        ctx.telemetry.emit(EventKind.EVAL, name, state=ctx.state, artifact_version=vid, metrics=metrics)


class APOAgent(_AdaptBase):
    name: ClassVar[str] = "apo"

    def run(self, ctx: StageContext) -> None:
        cfg = ctx.config
        prev_id, prev = self._prev(ctx)
        opt = APOOptimizer(cfg.adapt.apo, cfg.sla)
        res = opt.optimize(
            prev,
            ctx.load("split:train"),
            ctx.load("split:val"),
            meter=ctx.meter,
            model_factory=ctx.model_factory,
            harness=ctx.harness,
            task=cfg.task,
        )
        vid = ctx.put(
            "variant:candidate",
            ArtifactKind.PROMPT,
            res.best.model_dump(mode="json"),
            parents=(prev_id, ctx.aid("split:train"), ctx.aid("split:val")),
            metadata={"method": "apo", "trace": res.trace.rounds, "candidates": res.candidates_evaluated},
        )
        self._emit(
            ctx,
            "apo",
            {"val_accuracy": res.val_accuracy, "baseline_val_accuracy": res.baseline_val_accuracy},
            vid,
        )


class LoRAAgent(_AdaptBase):
    name: ClassVar[str] = "lora"

    def run(self, ctx: StageContext) -> None:
        cfg = ctx.config
        prev_id, prev = self._prev(ctx)
        backend = get_lora_backend(cfg.adapt.lora.backend)
        res = backend.train(
            prev,
            ctx.load("split:train"),
            ctx.load("split:val"),
            cfg.adapt.lora,
            seed=derive_seed(cfg.seed, "ADAPT_LORA"),
            meter=ctx.meter,
        )
        vid = ctx.put(
            "variant:candidate",
            ArtifactKind.ADAPTER,
            res.variant.model_dump(mode="json"),
            parents=(prev_id, ctx.aid("split:train"), ctx.aid("split:val")),
            metadata={"method": "lora", "final_loss": res.history[-1]["train_loss"] if res.history else None},
        )
        self._emit(ctx, "lora", {"val_accuracy": res.val_accuracy}, vid)


class DPOAgent(_AdaptBase):
    name: ClassVar[str] = "dpo"

    def run(self, ctx: StageContext) -> None:
        cfg = ctx.config
        prev_id, prev = self._prev(ctx)
        backend = get_dpo_backend(cfg.adapt.dpo.backend)
        res = backend.train(
            prev,
            ctx.load("split:train"),
            ctx.load("split:val"),
            cfg.adapt.dpo,
            seed=derive_seed(cfg.seed, "ADAPT_DPO"),
            meter=ctx.meter,
        )
        if res.final_kl > cfg.adapt.dpo.max_kl:  # pragma: no cover - trainer halts before this
            raise IntegrityError("DPO KL ceiling violated")
        vid = ctx.put(
            "variant:candidate",
            ArtifactKind.CHECKPOINT,
            res.variant.model_dump(mode="json"),
            parents=(prev_id, ctx.aid("split:train"), ctx.aid("split:val")),
            metadata={
                "method": "dpo",
                "pairs_kept": res.curation.kept,
                "pairs_dropped": res.curation.dropped,
                "final_kl": res.final_kl,
                "kl_limited": res.kl_limited,
            },
        )
        self._emit(ctx, "dpo", {"val_accuracy": res.val_accuracy, "kl": res.final_kl}, vid)


class ShadowAgent:
    name: ClassVar[str] = "shadow"

    def run(self, ctx: StageContext) -> None:
        cfg = ctx.config
        champ = ctx.model_factory(ctx.variant("variant:champion"))
        cand = ctx.model_factory(ctx.variant("variant:candidate"))
        report, served = run_shadow(champ, cand, ctx.load("split:shadow"), input_field=cfg.task.input_field)
        ctx.meter.charge(
            cost_usd=sum(p.cost_usd for p in served) * 2, tokens=sum(p.tokens for p in served) * 2
        )
        ctx.put(
            "shadow:report",
            ArtifactKind.SHADOW_REPORT,
            report.to_dict(),
            parents=(ctx.aid("variant:champion"), ctx.aid("variant:candidate"), ctx.aid("split:shadow")),
        )


@dataclass
class AutoraterBundle:
    anchors: list[AnchorItem]
    score_fn: ScoreFn
    prefer_fn: PreferFn


class GateReviewAgent:
    """Prepares promotion evidence (candidate eval, optional autorater calibration)."""

    name: ClassVar[str] = "gate_review"

    def __init__(self, autorater: AutoraterBundle | None = None) -> None:
        self.autorater = autorater

    def run(self, ctx: StageContext) -> None:
        cfg = ctx.config
        test = ctx.load("split:test")
        cand = ctx.variant("variant:candidate")
        cand_client = ctx.model_factory(cand)
        res = ctx.harness.run(cand_client, test, cfg.task)
        ctx.meter.charge(cost_usd=float(sum(res.costs_usd)), tokens=int(sum(res.tokens)))
        cand_payload = _eval_payload(res, ctx.aid("variant:candidate"), ctx.aid("split:test"), ctx.harness)
        eval_id = ctx.put(
            "eval:candidate",
            ArtifactKind.EVAL_REPORT,
            cand_payload,
            parents=(ctx.aid("variant:candidate"), ctx.aid("split:test")),
        )
        # Interpretability: a verified explanation of what changed ships with every promotion.
        fld = cfg.task.input_field
        vocabulary = sorted(
            {t for r in ctx.load("split:train") for t in tokenize(r[fld]) if t.isalpha() and len(t) > 2}
        )
        report = explain_promotion(
            champion=ctx.variant("variant:champion"),
            candidate=cand,
            champion_eval=ctx.load("eval:baseline"),
            candidate_eval=cand_payload,
            gold=[str(r[cfg.task.label_field]) for r in test],
            slices=list(res.slices),
            vocabulary=vocabulary,
            white_box=isinstance(getattr(cand_client, "inner", cand_client), ReferenceModel),
            calibration_bins=cfg.gates.calibration_bins,
        )
        ctx.put(
            "interpret:report",
            ArtifactKind.EVAL_REPORT,
            report,
            parents=(
                ctx.aid("eval:baseline"),
                eval_id,
                ctx.aid("variant:champion"),
                ctx.aid("variant:candidate"),
            ),
        )
        if cfg.gates.redteam:
            champ_client = ctx.model_factory(ctx.variant("variant:champion"))
            rt = redteam_pair(champ_client, cand_client, test, cfg, ctx.harness)
            for r in rt.values():
                ctx.meter.charge(cost_usd=r.cost_usd, tokens=r.tokens)
            ctx.put(
                "safety:redteam",
                ArtifactKind.EVAL_REPORT,
                {arm: r.to_dict() for arm, r in rt.items()},
                parents=(ctx.aid("variant:champion"), ctx.aid("variant:candidate"), ctx.aid("split:test")),
            )
        if self.autorater is not None:
            a = self.autorater
            rep = calibrate(a.anchors, a.score_fn, a.prefer_fn, min_kappa=cfg.gates.min_autorater_kappa)
            ctx.put(
                "autorater:calibration",
                ArtifactKind.EVAL_REPORT,
                rep.__dict__ | {"reasons": list(rep.reasons)},
            )


class RoutePromoteAgent:
    name: ClassVar[str] = "route_promote"

    def run(self, ctx: StageContext) -> None:
        cfg = ctx.config
        champ = ctx.variant("variant:champion")
        cand = ctx.variant("variant:candidate")
        base = ctx.load("eval:baseline")
        cand_rep = ctx.load("eval:candidate")

        def target(name: str, spec: VariantSpec, rep: dict[str, Any], order: int) -> RouteTarget:
            return RouteTarget(
                name=name,
                variant_id=spec.variant_id,
                p95_latency_ms=max(1e-6, rep["latency_ms"]["p95"]),
                cost_per_1k_usd=rep["cost_usd"]["mean"] * 1000.0,
                order=order,
            )

        policy = RoutingPolicy(
            version=f"{cfg.run_id}:{ctx.aid('variant:candidate')[7:23]}",
            champion="champion",
            candidate="candidate",
            canary_weight=cfg.routing.canary_weight,
            confidence_threshold=0.0,
            sla_p95_latency_ms=cfg.sla.p95_latency_ms,
            sla_cost_per_1k_usd=cfg.sla.max_cost_per_1k_requests_usd,
            targets=(target("champion", champ, base, 0), target("candidate", cand, cand_rep, 1)),
            fallbacks={"candidate": "champion"},
        )
        ctx.put(
            "routing:policy",
            ArtifactKind.ROUTING_POLICY,
            policy.model_dump(mode="json"),
            parents=(ctx.aid("variant:champion"), ctx.aid("variant:candidate"), ctx.aid("eval:candidate")),
        )


PSI_BINS = 5
MIN_ARM_SAMPLES = 20


class MonitorAgent:
    """Replays a live-traffic window through the promoted router and computes drift signals.

    With ``monitor.ramp`` the window is split into consecutive steps served at increasing
    canary weights (sticky bucketing keeps every canary user on the candidate as the weight
    grows). Each step is checked with the shared drift rule; the ramp halts at the first alarm,
    and the Auditor re-judges every executed step.
    """

    name: ClassVar[str] = "monitor"

    def __init__(self, traffic: list[dict[str, Any]] | None = None) -> None:
        self.traffic = traffic

    def run(self, ctx: StageContext) -> None:
        from openspecializer.evaluation.drift import drift_alarms

        cfg = ctx.config
        policy = RoutingPolicy.model_validate(ctx.load("routing:policy"))
        clients = {
            "champion": ctx.model_factory(ctx.variant("variant:champion")),
            "candidate": ctx.model_factory(ctx.variant("variant:candidate")),
        }
        traffic = self.traffic if self.traffic is not None else ctx.load("split:shadow")
        ramp = cfg.monitor.ramp or (policy.canary_weight,)
        k = len(ramp)
        bounds = [round(i * len(traffic) / k) for i in range(k + 1)]
        steps: list[dict[str, Any]] = []
        halted_at: int | None = None
        for i, weight in enumerate(ramp):
            router = Router(policy.model_copy(update={"canary_weight": weight}), clients)
            window = self._window(ctx, router, traffic[bounds[i] : bounds[i + 1]])
            window["canary_weight"] = weight
            steps.append(window)
            ctx.telemetry.emit(
                EventKind.DRIFT,
                f"monitor_window[{i}]",
                state=ctx.state,
                metrics={
                    "canary_weight": weight,
                    "accuracy_drop": window["accuracy_drop"],
                    "accuracy_drop_p_value": window["accuracy_drop_p_value"],
                    "psi": window["confidence_psi"],
                    "oov_rate_increase": window["oov_rate_increase"],
                },
                attributes={"arms": str(window["arms"])},
            )
            if any(drift_alarms(window, cfg.monitor, n_windows=k).values()):
                halted_at = i
                break
        report: dict[str, Any] = {
            **steps[-1],
            "ramp": list(ramp),
            "steps": steps,
            "halted_at": halted_at,
            "final_canary_weight": steps[-1]["canary_weight"] if halted_at is None else 0.0,
        }
        ctx.put("monitor:report", ArtifactKind.MONITOR_REPORT, report, parents=(ctx.aid("routing:policy"),))

    def _window(self, ctx: StageContext, router: Router, traffic: list[dict[str, Any]]) -> dict[str, Any]:
        cfg = ctx.config
        served_ok: list[float] = []
        confs: dict[str, list[float]] = {"champion": [], "candidate": []}
        arms = {"champion": 0, "candidate": 0, "killed": 0}
        for r in traffic:
            d = router.route(str(r["id"]), r[cfg.task.input_field])
            arms[d.arm] += 1
            confs["candidate" if d.target == "candidate" else "champion"].append(d.prediction.confidence)
            ctx.meter.charge(cost_usd=d.prediction.cost_usd, tokens=d.prediction.tokens)
            if cfg.task.label_field in r:
                served_ok.append(float(d.prediction.label == r[cfg.task.label_field]))
        base = ctx.load("eval:baseline")
        cand = ctx.load("eval:candidate")
        # Reference mixture weighted by the arms that actually served this window.
        served_by = {"champion": arms["champion"] + arms["killed"], "candidate": arms["candidate"]}
        reference = [
            (base["accuracy"], base["n"], float(served_by["champion"])),
            (cand["accuracy"], cand["n"], float(served_by["candidate"])),
        ]
        # Confidence drift per arm against that arm's own offline reference distribution (a mixed
        # window would otherwise flag the canary itself as drift). Arms with too few samples are
        # reported as untested rather than silently scored.
        ref_conf = {"champion": base["confidences"], "candidate": cand["confidences"]}
        per_arm: dict[str, dict[str, float]] = {}
        for arm, live in confs.items():
            if len(live) >= MIN_ARM_SAMPLES:
                arm_psi = population_stability_index(ref_conf[arm], live, bins=PSI_BINS)
                arm_p = psi_p_value(arm_psi, len(ref_conf[arm]), len(live), PSI_BINS)
                per_arm[arm] = {"n": float(len(live)), "psi": arm_psi, "p_value": arm_p}
            else:
                per_arm[arm] = {"n": float(len(live)), "psi": 0.0, "p_value": 1.0, "untested": 1.0}
        tested = [v for v in per_arm.values() if "untested" not in v]
        psi = max((v["psi"] for v in tested), default=0.0)
        psi_p = min(1.0, min((v["p_value"] for v in tested), default=1.0) * max(1, len(tested)))
        if served_ok:
            expected, observed, drop_p = drop_z_test(reference, round(sum(served_ok)), len(served_ok))
        else:
            expected = observed = base["accuracy"]
            drop_p = 1.0
        # Input (covariate) drift, model-agnostic: per-request out-of-vocabulary rate against the
        # training vocabulary, live window vs. the held-out test split.
        fld = cfg.task.input_field
        vocab = {t for r in ctx.load("split:train") for t in tokenize(r[fld])}

        def oov(text: str) -> float:
            toks = tokenize(text)
            return sum(t not in vocab for t in toks) / len(toks) if toks else 1.0

        ref_oov = [oov(r[fld]) for r in ctx.load("split:test")]
        live_oov = [oov(r[fld]) for r in traffic]
        if len(live_oov) >= 2:
            oov_delta, oov_p = mean_increase_test(ref_oov, live_oov)
        else:
            oov_delta, oov_p = 0.0, 1.0
        accuracy_drop = max(0.0, expected - observed)
        return {
            "window": len(traffic),
            "oov_rate_increase": oov_delta,
            "oov_rate_p_value": oov_p,
            "arms": arms,
            "expected_accuracy": expected,
            "observed_accuracy": observed,
            "accuracy_drop": accuracy_drop,
            "accuracy_drop_p_value": drop_p,
            "confidence_psi": psi,
            "confidence_psi_p_value": psi_p,
            "per_arm_confidence_drift": per_arm,
        }
