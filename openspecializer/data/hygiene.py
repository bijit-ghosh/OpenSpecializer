"""Data hygiene pipeline.

Stages (each deterministic and individually reported):

1. schema enforcement          -> rejects malformed records (fail-closed above a rate)
2. PII scrubbing               -> typed placeholders, counts per type
3. exact dedup                 -> normalized-text SHA-256
4. near dedup                  -> MinHash + LSH banding, Jaccard threshold
5. toxicity filter             -> pluggable scorer (lexicon default)
6. contamination filter        -> n-gram overlap vs. held-out golden / eval sets
7. quality scoring             -> pluggable scorer (heuristic default)
8. stratified split            -> train/val/test/shadow by seeded hash, per stratum
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from openspecializer.core.errors import DataContractError
from openspecializer.core.hashing import dataset_hash, derive_seed, sha256_hex
from openspecializer.core.schemas import HygieneConfig, TaskSpec
from openspecializer.data.pii import contains_pii, scrub_pii
from openspecializer.data.text import MinHasher, ngrams, normalize, shingles, tokenize

Record = dict[str, Any]
SPLITS = ("train", "val", "test", "shadow")

DEFAULT_TOXIC_LEXICON = frozenset({"idiot", "stupid", "hate you", "kill yourself", "moron", "scum"})


def lexicon_toxicity(text: str, lexicon: frozenset[str] = DEFAULT_TOXIC_LEXICON) -> float:
    t = normalize(text)
    hits = sum(1 for term in lexicon if term in t)
    return min(1.0, hits / 2.0)


def heuristic_quality(text: str) -> float:
    """Cheap, deterministic quality proxy in [0, 1] (length, lexical diversity, alpha ratio)."""
    toks = tokenize(text)
    if not toks:
        return 0.0
    length = min(1.0, len(toks) / 8.0)
    diversity = len(set(toks)) / len(toks)
    alpha = sum(c.isalpha() for c in text) / max(1, len(text))
    return float(np.clip(0.4 * length + 0.3 * diversity + 0.3 * min(1.0, alpha / 0.6), 0, 1))


def load_jsonl(path: str | Path) -> list[Record]:
    records: list[Record] = []
    with Path(path).open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataContractError(f"{path}:{i + 1}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise DataContractError(f"{path}:{i + 1}: record must be a JSON object")
            records.append(obj)
    return records


@dataclass
class HygieneReport:
    input_count: int
    output_count: int
    removed: dict[str, int]
    pii_scrubbed: dict[str, int]
    split_counts: dict[str, int]
    split_hashes: dict[str, str]
    label_distribution: dict[str, dict[str, int]]
    mean_quality: float
    schema_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_count": self.input_count,
            "output_count": self.output_count,
            "removed": dict(sorted(self.removed.items())),
            "pii_scrubbed": dict(sorted(self.pii_scrubbed.items())),
            "split_counts": self.split_counts,
            "split_hashes": self.split_hashes,
            "label_distribution": self.label_distribution,
            "mean_quality": round(self.mean_quality, 6),
            "schema_errors": self.schema_errors[:50],
        }


@dataclass
class HygieneResult:
    splits: dict[str, list[Record]]
    report: HygieneReport


class HygienePipeline:
    def __init__(
        self,
        config: HygieneConfig,
        task: TaskSpec,
        *,
        seed: int,
        required_fields: Sequence[str],
        toxicity_fn: Callable[[str], float] = lexicon_toxicity,
        quality_fn: Callable[[str], float] = heuristic_quality,
        max_schema_error_rate: float = 0.05,
    ) -> None:
        self.cfg = config
        self.task = task
        self.seed = seed
        self.required = tuple(required_fields)
        self.toxicity_fn = toxicity_fn
        self.quality_fn = quality_fn
        self.max_schema_error_rate = max_schema_error_rate

    # -- 1. schema ---------------------------------------------------------------------------
    def _validate(self, rec: Mapping[str, Any], idx: int) -> str | None:
        for f in self.required:
            if f not in rec:
                return f"record {idx}: missing field {f!r}"
        if not isinstance(rec.get(self.task.input_field), str) or not rec[self.task.input_field].strip():
            return f"record {idx}: {self.task.input_field!r} must be a non-empty string"
        if not isinstance(rec.get("id"), (str, int)):
            return f"record {idx}: 'id' must be str or int"
        label = rec.get(self.task.label_field)
        if self.task.labels and label not in self.task.labels:
            return f"record {idx}: label {label!r} not in task labels"
        return None

    def run(self, records: Sequence[Mapping[str, Any]], *, eval_sets: Iterable[str] = ()) -> HygieneResult:
        removed: Counter[str] = Counter()
        pii_counts: Counter[str] = Counter()
        errors: list[str] = []
        valid: list[Record] = []
        seen_ids: set[str] = set()
        for i, rec in enumerate(records):
            err = self._validate(rec, i)
            if err is None and str(rec["id"]) in seen_ids:
                err = f"record {i}: duplicate id {rec['id']!r}"
            if err:
                errors.append(err)
                removed["schema"] += 1
                continue
            seen_ids.add(str(rec["id"]))
            valid.append(dict(rec))
        if records and len(errors) / len(records) > self.max_schema_error_rate:
            raise DataContractError(
                f"schema error rate {len(errors) / len(records):.2%} exceeds "
                f"{self.max_schema_error_rate:.2%}; first errors: {errors[:3]}"
            )

        # Canonical order: results never depend on input order (which duplicate survives, etc.).
        valid.sort(key=lambda r: str(r["id"]))

        # -- 2. PII ---------------------------------------------------------------------------
        inp = self.task.input_field
        for rec in valid:
            rec[inp], c = scrub_pii(rec[inp])
            pii_counts.update(c)

        # -- 3. exact dedup -------------------------------------------------------------------
        exact: list[Record] = []
        seen_text: set[str] = set()
        for rec in valid:
            h = sha256_hex(normalize(rec[inp]))
            if h in seen_text:
                removed["exact_duplicate"] += 1
                continue
            seen_text.add(h)
            exact.append(rec)

        # -- 4. near dedup (MinHash + LSH) ----------------------------------------------------
        near = self._near_dedup(exact, removed)

        # -- 5/6/7. toxicity, contamination, quality -----------------------------------------
        eval_grams: set[tuple[str, ...]] = set()
        n = self.cfg.contamination_ngram
        for text in eval_sets:
            eval_grams |= ngrams(tokenize(text), n)
        kept: list[Record] = []
        qualities: list[float] = []
        for rec in near:
            text = rec[inp]
            if self.toxicity_fn(text) > self.cfg.max_toxicity:
                removed["toxicity"] += 1
                continue
            if eval_grams:
                grams = ngrams(tokenize(text), n)
                if grams and len(grams & eval_grams) / len(grams) >= self.cfg.contamination_threshold:
                    removed["contamination"] += 1
                    continue
            q = self.quality_fn(text)
            if q < self.cfg.min_quality:
                removed["low_quality"] += 1
                continue
            rec["_quality"] = round(q, 6)
            qualities.append(q)
            kept.append(rec)

        # -- 8. stratified split + cross-split decontamination ---------------------------------
        splits = self._split(kept)
        splits = self._decontaminate(splits, removed)
        for name, rows in splits.items():
            for r in rows:
                if contains_pii(r[inp]):  # defense in depth: must never happen post-scrub
                    raise DataContractError(f"PII survived scrubbing in split {name}: id={r['id']}")
        label_dist = {
            s: dict(sorted(Counter(str(r.get(self.task.label_field)) for r in rows).items()))
            for s, rows in splits.items()
        }
        report = HygieneReport(
            input_count=len(records),
            output_count=sum(len(v) for v in splits.values()),
            removed=dict(removed),
            pii_scrubbed=dict(pii_counts),
            split_counts={s: len(v) for s, v in splits.items()},
            split_hashes={s: dataset_hash(v) for s, v in splits.items()},
            label_distribution=label_dist,
            mean_quality=float(np.mean(qualities)) if qualities else 0.0,
            schema_errors=errors,
        )
        return HygieneResult(splits=splits, report=report)

    def _near_dedup(self, records: list[Record], removed: Counter[str]) -> list[Record]:
        cfg = self.cfg
        hasher = MinHasher(cfg.minhash_permutations, derive_seed(self.seed, "hygiene", "minhash"))
        bands = max(1, cfg.minhash_permutations // 4)
        rows = cfg.minhash_permutations // bands
        buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
        sigs: list[np.ndarray] = []
        kept: list[Record] = []
        for rec in records:
            sig = hasher.signature(shingles(rec[self.task.input_field], cfg.shingle_size))
            candidates: set[int] = set()
            for b in range(bands):
                key = (b, tuple(int(v) for v in sig[b * rows : (b + 1) * rows]))
                candidates.update(buckets.get(key, ()))
            if any(MinHasher.jaccard(sig, sigs[c]) >= cfg.near_dup_threshold for c in sorted(candidates)):
                removed["near_duplicate"] += 1
                continue
            idx = len(sigs)
            sigs.append(sig)
            for b in range(bands):
                buckets[(b, tuple(int(v) for v in sig[b * rows : (b + 1) * rows]))].append(idx)
            kept.append(rec)
        return kept

    def _decontaminate(
        self, splits: dict[str, list[Record]], removed: Counter[str]
    ) -> dict[str, list[Record]]:
        """Drop held-out records whose n-gram overlap with *train* reaches the contamination
        threshold (the same rule the Auditor enforces), so near-duplicates that slipped past
        MinHash cannot straddle the train / held-out boundary."""
        n = self.cfg.contamination_ngram
        inp = self.task.input_field
        train_grams: set[tuple[str, ...]] = set()
        for r in splits["train"]:
            train_grams |= ngrams(tokenize(r[inp]), n)
        out = {"train": splits["train"]}
        for name in ("val", "test", "shadow"):
            kept_rows = []
            for r in splits[name]:
                g = ngrams(tokenize(r[inp]), n)
                if g and len(g & train_grams) / len(g) >= self.cfg.contamination_threshold:
                    removed["cross_split_leakage"] += 1
                    continue
                kept_rows.append(r)
            out[name] = kept_rows
        return out

    def _split(self, records: list[Record]) -> dict[str, list[Record]]:
        strat = self.task.stratify_field
        groups: dict[str, list[Record]] = defaultdict(list)
        for r in records:
            groups[str(r.get(strat)) if strat else "_all"].append(r)
        out: dict[str, list[Record]] = {s: [] for s in SPLITS}
        ratios = self.cfg.split_ratios
        for key in sorted(groups):
            # Seeded, content-addressed order: independent of input order.
            rows = sorted(groups[key], key=lambda r: sha256_hex(f"{self.seed}|{r['id']}"))
            n = len(rows)
            bounds: list[int] = []
            acc = 0.0
            for s in SPLITS:
                acc += ratios[s]
                bounds.append(round(acc * n))
            start = 0
            for s, end in zip(SPLITS, bounds, strict=True):
                out[s].extend(rows[start:end])
                start = end
        for s in SPLITS:
            out[s].sort(key=lambda r: str(r["id"]))
        return out
