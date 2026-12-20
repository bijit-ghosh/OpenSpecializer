"""Automatic Prompt Optimization (APO).

Deterministic beam search over (system instruction, few-shot exemplars):

* **Seed candidates**: the current prompt plus configured candidate instructions.
* **Structured error analysis** ("textual gradient"): on the *validation* split, collect the
  confusion pairs the beam leader gets wrong and mine the most discriminative training tokens
  for each under-recalled label; propose instruction edits that add them as label definitions.
* **Exemplar search**: per label, pick the most central (prototype) training example; try
  adding/removing exemplars.
* **Selection**: score = val accuracy − cost penalty; ties broken by shorter prompt, then by
  canonical hash, so the search is fully deterministic. Candidates whose projected cost or
  latency would violate the SLA envelope are discarded, not silently clipped.

The test split is never touched here (it is reserved for gating).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from openspecializer.core.budget import BudgetMeter
from openspecializer.core.hashing import content_hash
from openspecializer.core.schemas import APOConfig, SLAEnvelope, TaskSpec
from openspecializer.data.text import tokenize
from openspecializer.evaluation.runner import EvalResult
from openspecializer.modeling import ModelClient, PromptSpec, ReferenceModel, VariantSpec, featurize

_STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "and",
        "or",
        "to",
        "of",
        "in",
        "on",
        "for",
        "is",
        "are",
        "was",
        "were",
        "be",
        "it",
        "this",
        "that",
        "my",
        "i",
        "you",
        "me",
        "we",
        "our",
        "your",
        "with",
        "at",
        "by",
        "from",
        "as",
        "can",
        "not",
        "no",
        "please",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
    ]
)


@dataclass
class APOTrace:
    rounds: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class APOResult:
    best: VariantSpec
    val_accuracy: float
    baseline_val_accuracy: float
    trace: APOTrace
    candidates_evaluated: int


def _score(res: EvalResult, cost_weight: float) -> float:
    mean_cost = float(np.mean(res.costs_usd)) if res.costs_usd else 0.0
    return res.accuracy - cost_weight * mean_cost * 1000.0


def mine_discriminative_tokens(
    train: Sequence[dict[str, Any]], labels: Sequence[str], *, top_k: int = 4, input_field: str = "input"
) -> dict[str, list[str]]:
    """Log-odds (with add-1 smoothing) of token-given-label vs. rest; deterministic ordering."""
    per: dict[str, Counter[str]] = defaultdict(Counter)
    total: Counter[str] = Counter()
    for r in train:
        toks = {t for t in tokenize(r[input_field]) if t.isalpha() and t not in _STOP and len(t) > 2}
        per[r["label"]].update(toks)
        total.update(toks)
    out: dict[str, list[str]] = {}
    n_label = Counter(r["label"] for r in train)
    n_all = len(train)
    for lab in labels:
        scores = []
        for tok, c in per[lab].items():
            rest = total[tok] - c
            lo = np.log((c + 1) / (n_label[lab] - c + 1)) - np.log(
                (rest + 1) / (n_all - n_label[lab] - rest + 1)
            )
            scores.append((-lo, tok))
        out[lab] = [t for _, t in sorted(scores)[:top_k]]
    return out


def _render_instruction(header: str, hints: dict[str, list[str]]) -> str:
    lines = [header.strip()] if header.strip() else []
    for lab in sorted(hints):
        if hints[lab]:
            lines.append(f"{lab}: {', '.join(hints[lab])}")
    return "\n".join(lines)


def _prototypes(train: Sequence[dict[str, Any]], labels: Sequence[str]) -> dict[str, tuple[str, str]]:
    protos: dict[str, tuple[str, str]] = {}
    for lab in labels:
        rows = [r for r in train if r["label"] == lab]
        if not rows:
            continue
        feats = np.stack([featurize(r["input"]) for r in rows])
        centroid = feats.mean(axis=0)
        sims = feats @ centroid
        best = min(range(len(rows)), key=lambda i: (-round(float(sims[i]), 12), str(rows[i]["id"])))
        protos[lab] = (rows[best]["input"], lab)
    return protos


class APOOptimizer:
    def __init__(self, config: APOConfig, sla: SLAEnvelope, *, cost_weight: float = 0.05) -> None:
        self.cfg = config
        self.sla = sla
        self.cost_weight = cost_weight

    def _feasible(self, res: EvalResult) -> bool:
        p95 = float(np.percentile(res.latencies_ms, 95)) if res.latencies_ms else 0.0
        cost_1k = float(np.mean(res.costs_usd)) * 1000.0 if res.costs_usd else 0.0
        return p95 <= self.sla.p95_latency_ms and cost_1k <= self.sla.max_cost_per_1k_requests_usd

    def optimize(
        self,
        start: VariantSpec,
        train: Sequence[dict[str, Any]],
        val: Sequence[dict[str, Any]],
        *,
        meter: BudgetMeter | None = None,
        model_factory: Callable[[VariantSpec], ModelClient] = ReferenceModel,
        harness: Any = None,
        task: TaskSpec | None = None,
    ) -> APOResult:
        """Search prompts. ``model_factory``/``harness`` let APO optimize *any* model under *any*
        harness (defaults: reference model, exact-label-match harness)."""
        from openspecializer.harness import DEFAULT_HARNESS

        h = harness or DEFAULT_HARNESS
        t = task or TaskSpec(name="apo", labels=start.labels)
        labels = start.labels
        cache: dict[str, EvalResult] = {}

        def run(spec: VariantSpec) -> EvalResult:
            key = content_hash(spec)
            if key not in cache:
                res = h.run(model_factory(spec), val, t)
                cache[key] = res
                if meter is not None:
                    meter.charge(cost_usd=float(sum(res.costs_usd)), tokens=int(sum(res.tokens)))
            return cache[key]

        baseline = run(start)
        protos = _prototypes(train, labels)
        mined = mine_discriminative_tokens(train, labels)

        seeds = [start] + [
            start.model_copy(update={"prompt": PromptSpec(instruction=ins, exemplars=start.prompt.exemplars)})
            for ins in self.cfg.candidate_instructions
        ]
        beam = self._select(seeds, run)
        trace = APOTrace()
        for rnd in range(self.cfg.rounds):
            proposals: list[VariantSpec] = []
            for spec in beam:
                res = run(spec)
                proposals.extend(self._propose(spec, res, val, mined, protos))
            pool = {content_hash(s): s for s in [*beam, *proposals]}
            beam = self._select(list(pool.values()), run)
            leader = run(beam[0])
            trace.rounds.append(
                {
                    "round": rnd,
                    "pool": len(pool),
                    "leader_val_accuracy": round(leader.accuracy, 6),
                    "leader_prompt_tokens": beam[0].prompt.prompt_tokens,
                }
            )
        best = beam[0]
        return APOResult(
            best=best,
            val_accuracy=run(best).accuracy,
            baseline_val_accuracy=baseline.accuracy,
            trace=trace,
            candidates_evaluated=len(cache),
        )

    def _select(self, specs: list[VariantSpec], run: Any) -> list[VariantSpec]:
        scored = []
        for s in specs:
            res = run(s)
            if not self._feasible(res):
                continue
            scored.append(
                (-round(_score(res, self.cost_weight), 12), s.prompt.prompt_tokens, content_hash(s), s)
            )
        if not scored:  # explicit: keep the unmodified start so the run fails at the gate, not here
            return specs[:1]
        scored.sort(key=lambda t: t[:3])
        return [t[3] for t in scored[: self.cfg.beam_width]]

    def _propose(
        self,
        spec: VariantSpec,
        res: EvalResult,
        val: Sequence[dict[str, Any]],
        mined: dict[str, list[str]],
        protos: dict[str, tuple[str, str]],
    ) -> list[VariantSpec]:
        labels = spec.labels
        # Structured error analysis: which gold labels are under-recalled?
        misses: Counter[str] = Counter()
        for r, pred in zip(val, res.predictions, strict=True):
            if pred != r["label"]:
                misses[r["label"]] += 1
        from openspecializer.modeling import parse_instruction

        current = parse_instruction(spec.prompt.instruction, labels)
        header = "\n".join(ln for ln in spec.prompt.instruction.splitlines() if ":" not in ln)
        out: list[VariantSpec] = []
        # (a) add definitions for the most-missed labels
        for lab, _ in sorted(misses.items(), key=lambda kv: (-kv[1], kv[0]))[:2]:
            hints = {k: list(v) for k, v in current.items()}
            new = [t for t in mined.get(lab, []) if t not in hints.get(lab, [])]
            if new:
                hints[lab] = hints.get(lab, []) + new[:2]
                out.append(self._with(spec, instruction=_render_instruction(header, hints)))
        # (b) full definitions for every label
        full = {lab: mined.get(lab, [])[:3] for lab in labels}
        out.append(self._with(spec, instruction=_render_instruction(header, full)))
        # (c) exemplar edits
        ex = list(spec.prompt.exemplars)
        if len(ex) < self.cfg.max_exemplars:
            for lab, _ in sorted(misses.items(), key=lambda kv: (-kv[1], kv[0]))[:1]:
                if lab in protos and protos[lab] not in ex:
                    out.append(self._with(spec, exemplars=(*ex, protos[lab])))
        if ex:
            out.append(self._with(spec, exemplars=tuple(ex[:-1])))
        return out

    @staticmethod
    def _with(
        spec: VariantSpec,
        *,
        instruction: str | None = None,
        exemplars: tuple[tuple[str, str], ...] | None = None,
    ) -> VariantSpec:
        prompt = PromptSpec(
            instruction=spec.prompt.instruction if instruction is None else instruction,
            exemplars=spec.prompt.exemplars if exemplars is None else exemplars,
        )
        return spec.model_copy(update={"prompt": prompt})
