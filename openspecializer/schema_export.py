"""Export JSON Schemas for every public contract (configs, manifests, verdicts, telemetry)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from openspecializer.core.schemas import (
    ArtifactManifest,
    RegistryEntry,
    RunConfig,
    SignedApproval,
    SignedVerdict,
    TelemetryEvent,
    TransitionRecord,
)
from openspecializer.modeling import VariantSpec
from openspecializer.routing.router import RoutingPolicy

CONTRACTS: dict[str, type[BaseModel]] = {
    "run_config": RunConfig,
    "artifact_manifest": ArtifactManifest,
    "transition_record": TransitionRecord,
    "auditor_verdict": SignedVerdict,
    "telemetry_event": TelemetryEvent,
    "variant_spec": VariantSpec,
    "routing_policy": RoutingPolicy,
    "signed_approval": SignedApproval,
    "registry_entry": RegistryEntry,
}


def render() -> dict[str, str]:
    return {
        f"{name}.schema.json": json.dumps(model.model_json_schema(), indent=2, sort_keys=True) + "\n"
        for name, model in CONTRACTS.items()
    }


def write(out_dir: str | Path = "schemas") -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for fname, text in render().items():
        p = out / fname
        p.write_text(text)
        paths.append(p)
    return paths


if __name__ == "__main__":  # pragma: no cover
    for p in write():
        print(p)  # noqa: T201
