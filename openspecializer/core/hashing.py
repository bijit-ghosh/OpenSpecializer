"""Canonical serialization and content hashing.

All lineage in OpenSpecializer is keyed on SHA-256 digests of *canonical JSON*: keys sorted,
no insignificant whitespace, UTF-8, floats rendered with ``repr`` semantics. Two semantically
equal objects therefore always share a digest, across processes and machines.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel


def _normalize(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return _normalize(obj.model_dump(mode="json"))
    if isinstance(obj, Mapping):
        return {str(k): _normalize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_normalize(v) for v in obj), key=lambda x: canonical_json(x))
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float cannot be hashed canonically: {obj!r}")
        return obj
    if hasattr(obj, "tolist"):  # numpy scalars / arrays
        return _normalize(obj.tolist())
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj
    raise TypeError(f"unsupported type for canonical hashing: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` to canonical JSON (sorted keys, compact separators)."""
    return json.dumps(_normalize(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def content_hash(obj: Any) -> str:
    """Return ``sha256:<hex>`` of the canonical JSON of ``obj``."""
    return "sha256:" + sha256_hex(canonical_json(obj))


def dataset_hash(records: Iterable[Mapping[str, Any]]) -> str:
    """Order-sensitive Merkle-style digest over records.

    Order matters on purpose: a split is defined by its exact record sequence.
    """
    h = hashlib.sha256()
    n = 0
    for rec in records:
        h.update(sha256_hex(canonical_json(rec)).encode("ascii"))
        n += 1
    h.update(f"|n={n}".encode("ascii"))
    return "sha256:" + h.hexdigest()


def derive_seed(root_seed: int, *scope: str) -> int:
    """Derive a stable 63-bit child seed for a named scope (e.g. ``("ADAPT", "apo")``).

    Each stage receives an independent, reproducible RNG stream so that adding randomness to
    one stage never perturbs another.
    """
    digest = hashlib.sha256(canonical_json([root_seed, *scope]).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def stable_seed_from_hash(digest: str) -> int:
    """Turn a ``sha256:<hex>`` digest into a numpy-compatible seed."""
    return int(digest.split(":", 1)[-1][:16], 16)
