"""Portable evidence bundles: one deterministic ``.tar.gz`` holding everything needed to verify
a run offline (config, auditor public key, transition log, signed verdicts, approvals and the
content-addressed artifact store), plus a ``BUNDLE_MANIFEST.json`` of per-file SHA-256 digests.

* **Deterministic**: sorted entries, zeroed mtimes/owners, fixed gzip header, so the same run
  always yields byte-identical bundles (the bundle digest can itself be signed or pinned).
* **Safe to open**: extraction refuses absolute paths, ``..`` traversal, links, devices and
  anything outside the expected layout, and checks every file against the manifest.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

from openspecializer.core.errors import IntegrityError
from openspecializer.core.schemas import RunConfig

MANIFEST = "BUNDLE_MANIFEST.json"
_TOP_FILES = ("config.json", "auditor_pubkey.hex", "transitions.jsonl")
_TOP_DIRS = ("verdicts", "artifacts", "approvals")
MAX_BUNDLE_BYTES = 2 * 1024**3


def _members(run_dir: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for name in _TOP_FILES:
        p = run_dir / name
        if not p.is_file():
            raise IntegrityError(f"run directory is missing {name}")
        out.append((name, p))
    for d in _TOP_DIRS:
        root = run_dir / d
        if root.is_dir():
            out += [(p.relative_to(run_dir).as_posix(), p) for p in root.rglob("*") if p.is_file()]
    return sorted(out)


def export_bundle(run_dir: str | Path, out: str | Path) -> str:
    """Write the bundle and return its ``sha256:`` digest."""
    d = Path(run_dir)
    members = _members(d)
    manifest = {
        "format": "openspecializer-evidence-bundle/1",
        "run_id": RunConfig.model_validate_json((d / "config.json").read_text()).run_id,
        "files": {name: "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest() for name, p in members},
    }
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        entries = [(MANIFEST, json.dumps(manifest, indent=2, sort_keys=True).encode())]
        entries += [(name, p.read_bytes()) for name, p in members]
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz:
        gz.write(tar_buf.getvalue())
    blob = raw.getvalue()
    Path(out).write_bytes(blob)
    return "sha256:" + hashlib.sha256(blob).hexdigest()


def _safe_name(name: str) -> str:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or not p.parts:
        raise IntegrityError(f"unsafe path in bundle: {name!r}")
    if not (name in (MANIFEST, *_TOP_FILES) or p.parts[0] in _TOP_DIRS):
        raise IntegrityError(f"unexpected path in bundle: {name!r}")
    return p.as_posix()


def import_bundle(bundle: str | Path, dest: str | Path) -> Path:
    """Safely extract ``bundle`` into ``dest`` and verify every file against the manifest."""
    src = Path(bundle)
    if src.stat().st_size > MAX_BUNDLE_BYTES:
        raise IntegrityError("bundle exceeds the size limit")
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {}
    total = 0
    with tarfile.open(src, mode="r:gz") as tar:
        for m in tar.getmembers():
            name = _safe_name(m.name)
            if not m.isfile():
                raise IntegrityError(f"bundle entry {name!r} is not a regular file")
            total += m.size
            if total > MAX_BUNDLE_BYTES:
                raise IntegrityError("bundle expands beyond the size limit")
            if name in files:
                raise IntegrityError(f"duplicate bundle entry {name!r}")
            fh = tar.extractfile(m)
            if fh is None:  # pragma: no cover - isfile() guarantees a stream
                raise IntegrityError(f"cannot read {name!r}")
            files[name] = fh.read()
    if MANIFEST not in files:
        raise IntegrityError("bundle has no manifest")
    manifest = json.loads(files.pop(MANIFEST))
    expected: dict[str, str] = manifest["files"]
    if set(expected) != set(files):
        raise IntegrityError("bundle contents do not match its manifest")
    for name, data in files.items():
        if "sha256:" + hashlib.sha256(data).hexdigest() != expected[name]:
            raise IntegrityError(f"bundle file {name!r} does not match its manifest digest")
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return out
