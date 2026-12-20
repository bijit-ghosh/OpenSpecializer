import pytest

from openspecializer.core.errors import DataContractError
from openspecializer.core.schemas import HygieneConfig, TaskSpec
from openspecializer.data.hygiene import HygienePipeline, heuristic_quality, lexicon_toxicity, load_jsonl
from openspecializer.data.pii import contains_pii, find_pii, scrub_pii
from openspecializer.data.text import MinHasher, shingles
from openspecializer.synthetic import generate

TASK = TaskSpec(name="t", labels=("billing", "technical", "account", "shipping", "escalate"))


def _pipe(seed=1, **kw):
    return HygienePipeline(
        HygieneConfig(contamination_ngram=10), TASK, seed=seed, required_fields=("id", "input", "label"), **kw
    )


@pytest.mark.parametrize(
    "text,kind",
    [
        ("mail me at a.b@example.org", "EMAIL"),
        ("ssn 123-45-6789", "SSN"),
        ("card 4111 1111 1111 1111", "CREDIT_CARD"),
        ("call (415) 555-0100", "PHONE"),
        ("host 192.168.1.20", "IPV4"),
    ],
)
def test_pii_detection_and_scrub(text, kind):
    assert find_pii(text)[kind] >= 1
    out, counts = scrub_pii(text)
    assert f"[{kind}]" in out and counts[kind] >= 1 and not contains_pii(out)


def test_luhn_rejects_random_digit_runs():
    assert find_pii("order 1234 5678 9012 3456")["CREDIT_CARD"] == 0
    assert scrub_pii("order 1234567890123456")[0].count("[CREDIT_CARD]") == 0


def test_minhash_similarity():
    h = MinHasher(64, seed=3)
    a = h.signature(shingles("the quick brown fox jumps over the lazy dog", 3))
    b = h.signature(shingles("the quick brown fox jumps over the lazy dog today", 3))
    c = h.signature(shingles("completely unrelated sentence about invoices", 3))
    assert MinHasher.jaccard(a, b) > 0.6 > MinHasher.jaccard(a, c)
    assert MinHasher.jaccard(h.signature([]), h.signature([])) == 1.0


def test_pipeline_removes_every_injected_defect():
    data, golden = generate(400, seed=3)
    res = _pipe().run(data, eval_sets=[g["input"] for g in golden])
    r = res.report
    assert r.removed["schema"] == 2
    assert r.removed["exact_duplicate"] == 15
    assert r.removed["near_duplicate"] >= 15
    assert r.removed["toxicity"] == 5
    assert r.removed["contamination"] == 5
    assert r.pii_scrubbed
    assert sum(r.split_counts.values()) == r.output_count
    for rows in res.splits.values():
        assert not any(contains_pii(x["input"]) for x in rows)
    ids = [{str(x["id"]) for x in rows} for rows in res.splits.values()]
    assert sum(len(s) for s in ids) == len(set().union(*ids))  # disjoint


def test_splits_are_deterministic_and_order_independent():
    data, _ = generate(300, seed=5)
    a = _pipe().run(data).report.split_hashes
    b = _pipe().run(list(reversed(data))).report.split_hashes
    assert a == b
    assert _pipe(seed=2).run(data).report.split_hashes != a


def test_stratification_keeps_label_coverage():
    data, _ = generate(400, seed=5)
    res = _pipe().run(data)
    for split in ("train", "test"):
        assert set(res.report.label_distribution[split]) == set(TASK.labels)


def test_schema_error_rate_is_fail_closed():
    bad = [{"id": i, "label": "billing"} for i in range(10)] + [
        {"id": 99, "input": "hi there friend", "label": "billing"}
    ]
    with pytest.raises(DataContractError, match="schema error rate"):
        _pipe().run(bad)


def test_schema_violations_are_reported():
    rows = [
        {"id": 1, "input": "valid request about an invoice refund please", "label": "billing"},
        {"id": 1, "input": "duplicate id here with words", "label": "billing"},
        {"id": 2, "input": "label is not allowed here", "label": "nope"},
        {"id": [3], "input": "weird id type in this row", "label": "billing"},
    ]
    pipe = HygienePipeline(
        HygieneConfig(), TASK, seed=0, required_fields=("id", "input", "label"), max_schema_error_rate=1.0
    )
    rep = pipe.run(rows).report
    assert rep.removed["schema"] == 3 and len(rep.schema_errors) == 3


def test_quality_and_toxicity_scorers():
    assert heuristic_quality("") == 0.0
    assert heuristic_quality("a detailed message describing the invoice problem clearly") > 0.6
    assert lexicon_toxicity("you idiot") > 0 and lexicon_toxicity("hello") == 0


def test_load_jsonl_errors(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n\n[1]\n')
    with pytest.raises(DataContractError, match="JSON object"):
        load_jsonl(p)
    p.write_text("{bad\n")
    with pytest.raises(DataContractError, match="invalid JSON"):
        load_jsonl(p)


def test_cross_split_decontamination_removes_straddling_near_duplicates():
    base = "please refund the duplicate invoice charge from last month on my premium subscription plan today"
    rows = [
        {
            "id": f"r{i}",
            "input": f"{base} variant {i} " + " ".join(f"w{i}x{j}" for j in range(3)),
            "label": "billing",
        }
        for i in range(40)
    ]
    cfg = HygieneConfig(contamination_ngram=8, near_dup_threshold=0.99)
    res = HygienePipeline(cfg, TASK, seed=0, required_fields=("id", "input", "label")).run(rows)
    assert res.report.removed.get("cross_split_leakage", 0) > 0
    assert res.splits["train"]
    assert sum(res.report.split_counts.values()) == res.report.output_count
