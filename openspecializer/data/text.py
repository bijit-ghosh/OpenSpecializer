"""Tokenization, shingling, MinHash and n-gram utilities shared by hygiene and models."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable

import numpy as np

_TOKEN = re.compile(r"[a-z0-9\[\]_']+")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower().strip()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(normalize(text))


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def stable_hash64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


_MERSENNE = (1 << 61) - 1


class MinHasher:
    """Deterministic MinHash with seeded universal hash permutations."""

    def __init__(self, num_perm: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _MERSENNE, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _MERSENNE, size=num_perm, dtype=np.uint64)
        self.num_perm = num_perm

    def signature(self, shingles: Iterable[str]) -> np.ndarray:
        hs = np.array(sorted({stable_hash64(s) % _MERSENNE for s in shingles}), dtype=object)
        if hs.size == 0:
            return np.full(self.num_perm, _MERSENNE, dtype=object)
        # Python ints (object dtype) avoid uint64 overflow; still vectorized per permutation.
        a = self.a.astype(object)[:, None]
        b = self.b.astype(object)[:, None]
        vals = (a * hs[None, :] + b) % _MERSENNE
        sig: np.ndarray = vals.min(axis=1)
        return sig

    @staticmethod
    def jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        return float(np.mean(sig_a == sig_b))


def shingles(text: str, k: int) -> set[str]:
    toks = tokenize(text)
    return {" ".join(g) for g in ngrams(toks, k)}
