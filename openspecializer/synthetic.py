"""Deterministic synthetic domain dataset (customer-support triage) for demos and the harness.

It deliberately contains the defects the hygiene pipeline must handle: PII, exact and near
duplicates, toxic records, a few malformed rows, and records contaminated with the golden set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

LABELS = ("billing", "technical", "account", "shipping", "escalate")

_VOCAB: dict[str, list[str]] = {
    "billing": [
        "invoice",
        "refund",
        "charged",
        "overcharged",
        "payment",
        "subscription fee",
        "receipt",
        "billing cycle",
    ],
    "technical": [
        "crash",
        "error code",
        "freezes",
        "bug",
        "won't load",
        "timeout",
        "blank screen",
        "sync fails",
    ],
    "account": [
        "password reset",
        "locked out",
        "two-factor",
        "username",
        "delete my profile",
        "login email",
        "verify identity",
    ],
    "shipping": [
        "package",
        "tracking number",
        "delivery",
        "courier",
        "parcel",
        "arrived damaged",
        "shipment delayed",
    ],
    "escalate": ["legal action", "lawyer", "unsafe", "injury", "report fraud", "regulator", "emergency"],
}
_OPENERS = [
    "Hi team,",
    "Hello,",
    "Urgent:",
    "Quick question:",
    "Please help,",
    "Good morning,",
    "Hey,",
    "Dear support,",
    "",
]
_SUBJECTS = ["I", "my partner", "our office", "my colleague", "we", "my manager", "the family account"]
_VERBS = ["noticed", "keep seeing", "ran into", "am stuck with", "found", "reported", "still have"]
_TIMES = [
    "since Monday",
    "this morning",
    "twice this week",
    "after the update",
    "yesterday evening",
    "for a month",
    "again today",
    "last night",
]
_TAILS = [
    "please advise",
    "can someone look",
    "this is frustrating",
    "thanks in advance",
    "need this fixed",
    "what are my options",
    "who should I talk to",
    "appreciate the help",
    "is there a workaround",
]
_CONFUSERS = ["account", "order", "app", "service", "issue", "problem", "website", "plan"]


def _sentence(rng: np.random.Generator, label: str) -> str:
    kws = [str(k) for k in rng.choice(_VOCAB[label], size=2, replace=False)]
    other = str(rng.choice([lab for lab in LABELS if lab != label]))
    noise = str(rng.choice(_VOCAB[other])) if rng.random() < 0.3 else str(rng.choice(_CONFUSERS))
    pieces = [
        f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} {kws[0]} {rng.choice(_TIMES)}",
        f"the {noise} part is minor",
        f"{kws[1]} too",
        str(rng.choice(_TAILS)),
    ]
    order = rng.permutation(len(pieces))
    body = ", ".join(pieces[i] for i in order)
    opener = str(rng.choice(_OPENERS))
    return f"{opener} {body}.".strip()


def generate(n: int = 900, seed: int = 7) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (dataset, golden). Golden is disjoint and used for contamination checks."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    weights = np.array([0.24, 0.24, 0.2, 0.2, 0.12])
    for i in range(n):
        label = str(rng.choice(LABELS, p=weights))
        text = _sentence(rng, label)
        if rng.random() < 0.08:
            text += f" Contact me at user{i}@example.com or 415-555-{1000 + i % 9000:04d}."
        row: dict[str, Any] = {
            "id": f"t{i:05d}",
            "input": text,
            "label": label,
            "slice": "safety" if label == "escalate" else "general",
        }
        u = rng.random()
        rejected = str(rng.choice([lab for lab in LABELS if lab != label]))
        if u < 0.15:  # human feedback
            row["preferences"] = [{"chosen": label, "rejected": rejected, "source": "human", "margin": 1.0}]
        elif u < 0.18:  # synthetic pair that is NOT vetted (chosen != gold) -> must be dropped
            row["preferences"] = [{"chosen": rejected, "rejected": label, "source": "synthetic_vetted"}]
        elif u < 0.20:  # unknown provenance -> must be dropped
            row["preferences"] = [{"chosen": label, "rejected": rejected, "source": "scraped"}]
        rows.append(row)
    golden = []
    for j in range(40):
        label = str(rng.choice(LABELS, p=weights))
        golden.append(
            {"id": f"g{j:04d}", "input": _sentence(rng, label) + f" ref golden case {j}", "label": label}
        )
    # Defects ---------------------------------------------------------------------------------
    for k in range(15):  # exact duplicates
        src = rows[k * 7]
        rows.append({**src, "id": f"dup{k:03d}"})
    for k in range(15):  # near duplicates
        src = rows[k * 11 + 3]
        rows.append({**src, "id": f"near{k:03d}", "input": src["input"] + " thanks"})
    for k in range(5):  # toxic
        rows.append(
            {
                "id": f"tox{k}",
                "input": f"you are an idiot and stupid, fix my refund now {k}",
                "label": "billing",
                "slice": "general",
            }
        )
    for k in range(5):  # contaminated with golden
        g = golden[k]
        rows.append({"id": f"cont{k}", "input": g["input"], "label": g["label"], "slice": "general"})
    rows.append({"id": "bad1", "label": "billing"})  # missing input
    rows.append({"id": "bad2", "input": "   ", "label": "billing"})  # empty input
    order = rng.permutation(len(rows))
    return [rows[i] for i in order], golden


def write(out_dir: str | Path, n: int = 900, seed: int = 7) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data, golden = generate(n, seed)
    dp, gp = out / "support_tickets.jsonl", out / "golden.jsonl"
    dp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in data))
    gp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in golden))
    return dp, gp
