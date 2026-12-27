"""Config loading (YAML or JSON) into the immutable :class:`RunConfig`."""

from __future__ import annotations

import difflib
import json
import types
import typing
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ValidationError

from openspecializer.core.errors import ConfigError, IntegrityError
from openspecializer.core.schemas import RunConfig


def load_config(path: str | Path) -> RunConfig:
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {p}: {exc}") from exc
    try:
        data: Any = json.loads(text) if p.suffix == ".json" else yaml.safe_load(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {p}: line {exc.lineno}, column {exc.colno}: {exc.msg}") from exc
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"line {mark.line + 1}, column {mark.column + 1}: " if mark is not None else ""
        problem = getattr(exc, "problem", None) or str(exc)
        raise ConfigError(f"invalid YAML in {p}: {where}{problem}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping, got {type(data).__name__} in {p}")
    try:
        return RunConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid config {p}:\n{format_validation_error(exc, RunConfig)}") from exc


def _model_at(model: type[BaseModel], loc: tuple[int | str, ...]) -> type[BaseModel] | None:
    """The pydantic model a validation-error location points into (best effort)."""
    cur: Any = model
    for part in loc:
        fields = getattr(cur, "model_fields", None)
        if fields is None or part not in fields:
            return None
        ann = fields[part].annotation
        origin = typing.get_origin(ann)
        if origin in (typing.Union, types.UnionType):
            ann = next(
                (a for a in typing.get_args(ann) if isinstance(a, type) and issubclass(a, BaseModel)), ann
            )
        cur = ann
    return cur if isinstance(cur, type) and issubclass(cur, BaseModel) else None


def format_validation_error(exc: ValidationError, model: type[BaseModel]) -> str:
    """One line per problem: ``field.path: message (got value)``, with did-you-mean for typos."""
    lines = []
    for err in exc.errors():
        loc = tuple(err["loc"])
        path = ".".join(str(x) for x in loc) or "<root>"
        msg = err["msg"]
        if err["type"] == "extra_forbidden" and loc:
            parent = _model_at(model, loc[:-1])
            if parent is not None:
                close = difflib.get_close_matches(str(loc[-1]), list(parent.model_fields), n=1)
                msg = "unknown field" + (f"; did you mean '{close[0]}'?" if close else "")
        elif "input" in err and err["type"] != "missing":
            got = repr(err["input"])
            msg += f" (got {got[:60] + '...' if len(got) > 60 else got})"
        lines.append(f"  - {path}: {msg}")
    return "\n".join(lines)


def read_run_config(run_dir: str | Path) -> RunConfig:
    """Load the frozen config of a run directory, with a clear error for anything else."""
    d = Path(run_dir)
    f = d / "config.json"
    if not d.is_dir():
        raise ConfigError(f"{d} is not a directory (expected an OpenSpecializer run directory)")
    if not f.is_file():
        raise ConfigError(f"{d} is not an OpenSpecializer run directory (no config.json)")
    try:
        return RunConfig.model_validate_json(f.read_text(encoding="utf-8"))
    except (ValidationError, ValueError) as exc:
        raise IntegrityError(f"{f} is corrupt or from an incompatible version: {exc}") from exc
