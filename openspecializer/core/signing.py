"""Ed25519 signing for Auditor verdicts.

The Auditor holds the private key; every other component (state machine, CI, humans) holds
only the public key, so a verdict can be verified but never forged by the pipeline itself.
"""

from __future__ import annotations

import os
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from openspecializer.core.errors import ConfigError, IntegrityError
from openspecializer.core.hashing import sha256_hex

KEY_ENV = "OPENSPECIALIZER_AUDITOR_KEY_PATH"


def _raw_public(pub: Ed25519PublicKey) -> bytes:
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


class VerifyingKey:
    def __init__(self, public_key: Ed25519PublicKey) -> None:
        self._pub = public_key
        self.key_id = "sha256:" + sha256_hex(_raw_public(public_key))

    @classmethod
    def from_bytes(cls, raw: bytes) -> VerifyingKey:
        try:
            return cls(Ed25519PublicKey.from_public_bytes(raw))
        except ValueError as exc:
            raise ConfigError(
                f"invalid Ed25519 public key: expected 32 bytes (64 hex chars), got {len(raw)}"
            ) from exc

    def to_bytes(self) -> bytes:
        return _raw_public(self._pub)

    def verify(self, message: bytes, signature_hex: str, key_id: str) -> None:
        if key_id != self.key_id:
            raise IntegrityError("verdict signed by an unknown auditor key")
        try:
            self._pub.verify(bytes.fromhex(signature_hex), message)
        except (InvalidSignature, ValueError) as exc:
            raise IntegrityError("invalid auditor signature") from exc


class SigningKey:
    def __init__(self, private_key: Ed25519PrivateKey) -> None:
        self._priv = private_key
        self.verifying_key = VerifyingKey(private_key.public_key())

    @property
    def key_id(self) -> str:
        return self.verifying_key.key_id

    @classmethod
    def generate_ephemeral(cls) -> SigningKey:
        """Ephemeral key for tests / local dev. Never implicit: callers must ask for it."""
        return cls(Ed25519PrivateKey.generate())

    @classmethod
    def from_seed(cls, seed: bytes) -> SigningKey:
        if len(seed) != 32:
            raise ConfigError("Ed25519 seed must be 32 bytes")
        return cls(Ed25519PrivateKey.from_private_bytes(seed))

    @classmethod
    def from_pem_file(cls, path: str | Path) -> SigningKey:
        try:
            data = Path(path).read_bytes()
        except OSError as exc:
            raise ConfigError(f"cannot read key file {path}: {exc.strerror or exc}") from exc
        try:
            key = serialization.load_pem_private_key(data, password=None)
        except TypeError as exc:  # encrypted PEM
            raise ConfigError(
                f"{path}: encrypted private keys are not supported (use a KMS/HSM mount)"
            ) from exc
        except ValueError as exc:
            raise ConfigError(f"{path} is not a valid PEM private key (generate one with `keygen`)") from exc
        if not isinstance(key, Ed25519PrivateKey):
            raise ConfigError("auditor key must be an Ed25519 private key")
        return cls(key)

    @classmethod
    def from_env(cls) -> SigningKey:
        path = os.environ.get(KEY_ENV)
        if not path:
            raise ConfigError(f"{KEY_ENV} is not set; refusing to run Auditor without a key (fail-closed)")
        return cls.from_pem_file(path)

    def to_pem(self) -> bytes:
        return self._priv.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )

    def sign(self, message: bytes) -> str:
        return self._priv.sign(message).hex()
