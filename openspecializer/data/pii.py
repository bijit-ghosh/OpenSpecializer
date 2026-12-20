"""Deterministic PII detection and scrubbing (regex + checksum validation)."""

from __future__ import annotations

import re
from collections import Counter

_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ \-]?){13,19}\b"),
    "PHONE": re.compile(r"(?<!\w)(?:\+?\d{1,2}[ .\-]?)?\(?\d{3}\)?[ .\-]?\d{3}[ .\-]?\d{4}(?!\w)"),
    "IPV4": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
}
_ORDER = ("EMAIL", "SSN", "CREDIT_CARD", "PHONE", "IPV4")


def _luhn_ok(candidate: str) -> bool:
    digits = [int(c) for c in candidate if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def find_pii(text: str) -> Counter[str]:
    found: Counter[str] = Counter()
    for kind in _ORDER:
        for m in _PATTERNS[kind].finditer(text):
            if kind == "CREDIT_CARD" and not _luhn_ok(m.group()):
                continue
            found[kind] += 1
    return found


def scrub_pii(text: str) -> tuple[str, Counter[str]]:
    """Replace PII spans with typed placeholders, e.g. ``[EMAIL]``. Returns (text, counts)."""
    counts: Counter[str] = Counter()
    out = text
    for kind in _ORDER:

        def repl(m: re.Match[str], kind: str = kind) -> str:
            if kind == "CREDIT_CARD" and not _luhn_ok(m.group()):
                return m.group()
            counts[kind] += 1
            return f"[{kind}]"

        out = _PATTERNS[kind].sub(repl, out)
    return out, counts


def contains_pii(text: str) -> bool:
    return bool(find_pii(text))
