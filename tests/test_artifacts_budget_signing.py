import pytest

from openspecializer.core.artifacts import ArtifactStore
from openspecializer.core.budget import BudgetMeter
from openspecializer.core.errors import BudgetExceededError, ConfigError, IntegrityError
from openspecializer.core.schemas import ArtifactKind, ArtifactManifest, StageBudget
from openspecializer.core.signing import KEY_ENV, SigningKey, VerifyingKey
from openspecializer.core.states import State


def _manifest(cfg, payload, parents=(), name="x"):
    return ArtifactManifest(
        kind=ArtifactKind.EVAL_REPORT,
        name=name,
        payload_sha256=payload,
        parents=parents,
        run_id=cfg.run_id,
        config_hash=cfg.config_hash,
        base_model=cfg.base_model,
        produced_in=State.INGEST,
    )


def test_store_roundtrip_and_lineage(tmp_path, cfg):
    s = ArtifactStore(tmp_path)
    p1 = s.put_json_payload({"a": 1})
    a1 = s.put(_manifest(cfg, p1))
    p2 = s.put_json_payload({"b": 2})
    a2 = s.put(_manifest(cfg, p2, parents=(a1,), name="y"))
    assert s.load(a2) == {"b": 2}
    assert s.lineage(a2) == [a1, a2]
    assert s.put(_manifest(cfg, p1)) == a1  # idempotent


def test_store_rejects_unknown_parent_and_missing_payload(tmp_path, cfg):
    s = ArtifactStore(tmp_path)
    p = s.put_json_payload(1)
    with pytest.raises(IntegrityError):
        s.put(_manifest(cfg, p, parents=("sha256:" + "f" * 64,)))
    with pytest.raises(IntegrityError):
        s.put(_manifest(cfg, "sha256:" + "a" * 64))
    with pytest.raises(IntegrityError):
        s.get("sha256:" + "b" * 64)


def test_store_detects_corruption_and_overwrite(tmp_path, cfg):
    s = ArtifactStore(tmp_path)
    p = s.put_json_payload({"a": 1})
    aid = s.put(_manifest(cfg, p))
    obj = tmp_path / "objects" / p.split(":")[1]
    obj.write_bytes(b"evil")
    with pytest.raises(IntegrityError, match="corrupted"):
        s.get_payload(p)
    with pytest.raises(IntegrityError, match="overwrite"):
        s.put_json_payload({"a": 1})
    mpath = tmp_path / "manifests" / (aid.split(":")[1] + ".json")
    mpath.write_text(mpath.read_text().replace('"x"', '"z"'))
    with pytest.raises(IntegrityError):
        s.get(aid)


def test_budget_meter():
    t = [0.0]
    b = StageBudget(max_cost_usd=1.0, max_wall_seconds=10, max_tokens=100)
    m = BudgetMeter("S", b, clock=lambda: t[0])
    m.charge(cost_usd=0.5, tokens=50)
    assert m.snapshot()["tokens"] == 50
    with pytest.raises(ValueError):
        m.charge(cost_usd=-1)
    with pytest.raises(BudgetExceededError, match="tokens"):
        m.charge(tokens=51)
    m2 = BudgetMeter("S", b, clock=lambda: t[0])
    with pytest.raises(BudgetExceededError, match="cost"):
        m2.charge(cost_usd=2)
    m3 = BudgetMeter("S", b, clock=lambda: t[0])
    t[0] = 11.0
    with pytest.raises(BudgetExceededError, match="wall"):
        m3.check()


def test_signing_roundtrip(tmp_path, monkeypatch):
    k = SigningKey.from_seed(b"\x01" * 32)
    sig = k.sign(b"msg")
    k.verifying_key.verify(b"msg", sig, k.key_id)
    with pytest.raises(IntegrityError):
        k.verifying_key.verify(b"other", sig, k.key_id)
    with pytest.raises(IntegrityError):
        k.verifying_key.verify(b"msg", "zz", k.key_id)
    with pytest.raises(IntegrityError, match="unknown auditor key"):
        k.verifying_key.verify(b"msg", sig, "sha256:nope")
    vk = VerifyingKey.from_bytes(k.verifying_key.to_bytes())
    assert vk.key_id == k.key_id
    with pytest.raises(ConfigError):
        SigningKey.from_seed(b"short")
    pem = tmp_path / "k.pem"
    pem.write_bytes(k.to_pem())
    monkeypatch.setenv(KEY_ENV, str(pem))
    assert SigningKey.from_env().key_id == k.key_id
    monkeypatch.delenv(KEY_ENV)
    with pytest.raises(ConfigError, match="fail-closed"):
        SigningKey.from_env()
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    other = ec.generate_private_key(ec.SECP256R1()).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    (tmp_path / "ec.pem").write_bytes(other)
    with pytest.raises(ConfigError):
        SigningKey.from_pem_file(tmp_path / "ec.pem")
