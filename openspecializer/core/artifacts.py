"""Content-addressed, write-once artifact store.

Payloads live under ``objects/<sha256>``; manifests under ``manifests/<artifact_id>.json``.
Writes are atomic (temp file + rename) and idempotent; any attempt to overwrite an existing
address with different bytes raises :class:`IntegrityError`. Reads re-verify the digest.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from openspecializer.core.errors import IntegrityError
from openspecializer.core.hashing import canonical_json, sha256_hex
from openspecializer.core.schemas import ArtifactManifest


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _write_once(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise IntegrityError(f"refusing to overwrite immutable object {path.name}")
        return
    _atomic_write(path, data)


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        (self.root / "objects").mkdir(parents=True, exist_ok=True)
        (self.root / "manifests").mkdir(parents=True, exist_ok=True)

    # -- payloads ---------------------------------------------------------------------------
    def put_payload(self, payload: bytes) -> str:
        digest = "sha256:" + sha256_hex(payload)
        _write_once(self.root / "objects" / digest.split(":")[1], payload)
        return digest

    def get_payload(self, digest: str) -> bytes:
        path = self.root / "objects" / digest.split(":", 1)[-1]
        if not path.exists():
            raise IntegrityError(f"missing payload {digest}")
        data = path.read_bytes()
        if "sha256:" + sha256_hex(data) != digest:
            raise IntegrityError(f"payload {digest} is corrupted")
        return data

    def put_json_payload(self, obj: Any) -> str:
        return self.put_payload(canonical_json(obj).encode("utf-8"))

    def get_json_payload(self, digest: str) -> Any:
        return json.loads(self.get_payload(digest))

    # -- manifests --------------------------------------------------------------------------
    def put(self, manifest: ArtifactManifest) -> str:
        self.get_payload(manifest.payload_sha256)  # payload must exist and verify
        for parent in manifest.parents:
            if not self.has(parent):
                raise IntegrityError(f"unknown lineage parent {parent}")
        aid = manifest.artifact_id
        _write_once(self._mpath(aid), canonical_json(manifest).encode("utf-8"))
        return aid

    def get(self, artifact_id: str) -> ArtifactManifest:
        path = self._mpath(artifact_id)
        if not path.exists():
            raise IntegrityError(f"unknown artifact {artifact_id}")
        manifest = ArtifactManifest.model_validate_json(path.read_bytes())
        if manifest.artifact_id != artifact_id:
            raise IntegrityError(f"manifest {artifact_id} is corrupted")
        return manifest

    def has(self, artifact_id: str) -> bool:
        return self._mpath(artifact_id).exists()

    def load(self, artifact_id: str) -> Any:
        return self.get_json_payload(self.get(artifact_id).payload_sha256)

    def lineage(self, artifact_id: str) -> list[str]:
        """Topologically ordered ancestry (deterministic, root-first)."""
        seen: dict[str, None] = {}

        def visit(aid: str) -> None:
            if aid in seen:
                return
            for p in sorted(self.get(aid).parents):
                visit(p)
            seen[aid] = None

        visit(artifact_id)
        return list(seen)

    def artifact_ids(self) -> list[str]:
        """Every manifest id in the store (sorted)."""
        return sorted("sha256:" + p.stem for p in (self.root / "manifests").glob("*.json"))

    def payload_digests(self) -> list[str]:
        return sorted("sha256:" + p.name for p in (self.root / "objects").iterdir() if p.is_file())

    def _mpath(self, artifact_id: str) -> Path:
        return self.root / "manifests" / f"{artifact_id.split(':', 1)[-1]}.json"
