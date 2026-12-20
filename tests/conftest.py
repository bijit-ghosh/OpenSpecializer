from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from openspecializer.core.schemas import RunConfig
from openspecializer.core.signing import SigningKey
from openspecializer.engine import Engine, RunResult
from openspecializer.readiness import demo_config


@pytest.fixture(scope="session")
def key() -> SigningKey:
    return SigningKey.from_seed(b"\x07" * 32)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="session")
def cfg(data_dir: Path) -> RunConfig:
    return demo_config(data_dir)


def make_cfg(data_dir: Path, **overrides: Any) -> RunConfig:
    return demo_config(data_dir, **overrides)


@pytest.fixture(scope="session")
def completed_run(
    cfg: RunConfig, key: SigningKey, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Engine, RunResult]:
    eng = Engine(cfg, tmp_path_factory.mktemp("run"), auditor_key=key)
    return eng, eng.run()
