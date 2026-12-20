import pytest
from pydantic import ValidationError

from openspecializer.core.config import load_config
from openspecializer.core.errors import ConfigError
from openspecializer.core.schemas import (
    AdaptConfig,
    CheckResult,
    Decision,
    HygieneConfig,
    RunConfig,
    Severity,
    VerdictBody,
)
from openspecializer.core.states import State


def test_example_config_loads():
    cfg = load_config("configs/support_triage.yaml")
    assert cfg.run_id.startswith("run-support-triage-")
    assert cfg.adapt.methods == ("apo", "lora", "dpo")


def test_run_id_changes_with_any_gate_threshold(cfg):
    other = cfg.model_copy(update={"gates": cfg.gates.model_copy(update={"alpha": 0.01})})
    assert RunConfig.model_validate(other.model_dump()).run_id != cfg.run_id


def test_missing_stage_budget_is_rejected(cfg):
    raw = cfg.model_dump(mode="json")
    del raw["budgets"]["ADAPT_LORA"]
    with pytest.raises(ValidationError, match="explicit budgets"):
        RunConfig.model_validate(raw)


def test_unknown_fields_forbidden(cfg):
    raw = cfg.model_dump(mode="json")
    raw["surprise"] = 1
    with pytest.raises(ValidationError):
        RunConfig.model_validate(raw)


def test_methods_must_be_cheapest_first():
    with pytest.raises(ValidationError):
        AdaptConfig(methods=("lora", "apo"))
    with pytest.raises(ValidationError):
        AdaptConfig(methods=())
    with pytest.raises(ValidationError):
        AdaptConfig(methods=("apo", "apo"))


def test_split_ratios_validated():
    with pytest.raises(ValidationError):
        HygieneConfig(split_ratios={"train": 0.5, "val": 0.5})
    with pytest.raises(ValidationError):
        HygieneConfig(split_ratios={"train": 0.9, "val": 0.1, "test": 0.1, "shadow": 0.1})


def test_verdict_decision_must_match_checks():
    common = dict(
        run_id="r",
        gate_from=State.INGEST,
        gate_to=State.HYGIENE,
        attempt=0,
        subject_hashes=(),
        policy_hash="p",
        auditor_version="1",
    )
    bad = CheckResult(name="x", passed=False, severity=Severity.CRITICAL)
    with pytest.raises(ValidationError):
        VerdictBody(decision=Decision.PASS, checks=(bad,), **common)
    with pytest.raises(ValidationError):
        VerdictBody(decision=Decision.PASS, checks=(), **common)
    warn = CheckResult(name="x", passed=False, severity=Severity.WARNING)
    assert VerdictBody(decision=Decision.PASS, checks=(warn,), **common)


def test_load_config_errors(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")
    (tmp_path / "list.yaml").write_text("- 1\n")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "list.yaml")
    (tmp_path / "bad.json").write_text('{"name": "x"}')
    with pytest.raises(ConfigError):
        load_config(tmp_path / "bad.json")


def test_published_json_schemas_are_up_to_date():
    from pathlib import Path

    from openspecializer.schema_export import render

    for fname, text in render().items():
        assert (Path("schemas") / fname).read_text() == text, f"run `make schemas`: {fname} is stale"


def test_schema_writer(tmp_path):
    from openspecializer.schema_export import CONTRACTS, write

    assert len(write(tmp_path)) == len(CONTRACTS)
