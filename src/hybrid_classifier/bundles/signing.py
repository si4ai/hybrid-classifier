"""crypto-agile manifest signing and verification against pinned out-of-band trust anchors."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Protocol, runtime_checkable

from hybrid_classifier.bundles.manifest import (
    BundleError,
    BundleManifest,
    SignatureRecord,
    canonical_manifest_bytes,
    loads_strict_json,
)

CLASSICAL_ALGORITHMS = ("ed25519",)
POST_QUANTUM_ALGORITHMS = ("ml-dsa-44", "ml-dsa-65", "ml-dsa-87")
POLICY_MODES = ("single", "transition", "dual_sig")


class SignatureError(BundleError):
    """signature verification failed."""


class SignatureDependencyError(SignatureError, ImportError):
    """an optional crypto backend is not installed."""


@runtime_checkable
class SignatureProvider(Protocol):
    """pluggable signer/verifier for one signature algorithm."""

    algorithm: str

    def sign(self, payload: bytes, private_key: bytes) -> bytes: ...

    def verify(self, payload: bytes, signature: bytes, public_key: bytes) -> bool: ...


# backward-compatible protocol names used by callers that only sign or only verify
SignatureSigner = SignatureProvider
SignatureVerifier = SignatureProvider


class Ed25519Provider:
    """Ed25519 via the cryptography package; keys are raw 32-byte values."""

    algorithm = "ed25519"

    @staticmethod
    def _backend() -> tuple[Any, Any, Any]:
        try:
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                Ed25519PrivateKey,
                Ed25519PublicKey,
            )
        except ImportError as exc:
            raise SignatureDependencyError(
                "ed25519 signing and verification need the 'cryptography' package; "
                "install it with: pip install cryptography (included by default in hybrid-classifier, or pip install 'hc-runtime[signing]')"
            ) from exc
        return Ed25519PrivateKey, Ed25519PublicKey, InvalidSignature

    def sign(self, payload: bytes, private_key: bytes) -> bytes:
        Ed25519PrivateKey, _, _ = self._backend()
        try:
            key = Ed25519PrivateKey.from_private_bytes(bytes(private_key))
        except ValueError as exc:
            raise SignatureError(f"invalid ed25519 private key: {exc}") from exc
        return key.sign(payload)

    def verify(self, payload: bytes, signature: bytes, public_key: bytes) -> bool:
        _, Ed25519PublicKey, InvalidSignature = self._backend()
        try:
            key = Ed25519PublicKey.from_public_bytes(bytes(public_key))
            key.verify(bytes(signature), payload)
        except (InvalidSignature, ValueError):
            return False
        return True

    @staticmethod
    def generate_keypair() -> tuple[bytes, bytes]:
        """return (private_key_raw_32, public_key_raw_32)."""

        from cryptography.hazmat.primitives import serialization

        Ed25519PrivateKey, _, _ = Ed25519Provider._backend()
        private = Ed25519PrivateKey.generate()
        raw_private = private.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        raw_public = private.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        return raw_private, raw_public


def load_ed25519_private_key(data: bytes) -> bytes:
    """normalize an Ed25519 private key file: 32 raw bytes, base64 of 32 bytes, or unencrypted PEM."""

    if len(data) == 32:
        return bytes(data)
    try:
        text = data.decode("ascii", errors="strict").strip()
    except UnicodeDecodeError as exc:
        raise SignatureError("ed25519 private key must be 32 raw bytes, base64 of 32 bytes, or PEM") from exc
    if "-----BEGIN" in text:
        if "ENCRYPTED" in text:
            raise SignatureError("encrypted PEM private keys are not supported; provide an unencrypted key")
        try:
            from cryptography.hazmat.primitives import serialization
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        except ImportError as exc:
            raise SignatureDependencyError(
                "ed25519 signing and verification need the 'cryptography' package; "
                "install it with: pip install cryptography"
            ) from exc
        try:
            key = serialization.load_pem_private_key(text.encode("ascii"), password=None)
        except (ValueError, TypeError) as exc:
            raise SignatureError(f"invalid PEM ed25519 private key: {exc}") from exc
        if not isinstance(key, Ed25519PrivateKey):
            raise SignatureError("PEM private key is not an Ed25519 key")
        return key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
    try:
        raw = base64.b64decode(text, validate=True)
    except Exception as exc:
        raise SignatureError("ed25519 private key must be 32 raw bytes, base64 of 32 bytes, or PEM") from exc
    if len(raw) != 32:
        raise SignatureError("base64 ed25519 private key must decode to 32 bytes")
    return raw


def load_ed25519_private_key_file(path: str | Path) -> bytes:
    """read and normalize an Ed25519 private key file (raw 32 bytes, base64, or PEM)."""

    return load_ed25519_private_key(Path(path).read_bytes())


def default_providers() -> dict[str, SignatureProvider]:
    """built-in providers. ML-DSA backends register here once available."""

    return {"ed25519": Ed25519Provider()}


@dataclass(frozen=True)
class SignaturePolicy:
    """which signatures a bundle must carry.

    - single: at least one valid signature from allowed_algorithms.
    - transition: same rule, used while allowed_algorithms holds both classical and
      post-quantum algorithms during migration.
    - dual_sig: at least one valid classical signature and one valid post-quantum
      signature, both from allowed_algorithms.

    every signature that is present must verify; an extra bad signature fails the bundle.
    """

    allow_unsigned: bool = False
    allowed_algorithms: tuple[str, ...] = ("ed25519",)
    required_algorithms: tuple[str, ...] = ()
    mode: Literal["single", "transition", "dual_sig"] = "single"

    def __post_init__(self) -> None:
        if self.mode not in POLICY_MODES:
            raise SignatureError(f"unknown signature policy mode {self.mode!r}")
        object.__setattr__(self, "allowed_algorithms", tuple(a.lower() for a in self.allowed_algorithms))
        object.__setattr__(self, "required_algorithms", tuple(a.lower() for a in self.required_algorithms))
        if not self.allowed_algorithms:
            raise SignatureError("allowed_algorithms must not be empty")
        for alg in self.required_algorithms:
            if alg not in self.allowed_algorithms:
                raise SignatureError(f"required algorithm {alg!r} is not in allowed_algorithms")


KEY_STATUSES = ("active", "deprecated", "revoked")


def parse_utc_timestamp(value: Any, name: str) -> datetime:
    """parse an ISO-8601 timestamp with an explicit UTC offset (Z or +00:00)."""

    if not isinstance(value, str) or not value:
        raise SignatureError(f"{name} must be an ISO-8601 UTC timestamp string")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SignatureError(f"{name} {value!r} is not an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(None):
        raise SignatureError(f"{name} {value!r} must carry an explicit UTC offset (Z or +00:00)")
    return parsed


@dataclass(frozen=True)
class TrustAnchor:
    """one pinned out-of-band public key.

    status supports key rotation: "active" (default), "deprecated" (still verifies,
    reported as a warning), or "revoked" (fails closed). not_after is an optional
    ISO-8601 UTC expiry; a key at or past not_after fails closed.
    """

    key_id: str
    alg: str
    pubkey_b64: str
    status: str = "active"
    not_after: str | None = None
    revocation_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, str) or self.status not in KEY_STATUSES:
            raise SignatureError(
                f"trust anchor {self.key_id!r} status must be one of {KEY_STATUSES}, got {self.status!r}"
            )
        if self.not_after is not None:
            parse_utc_timestamp(self.not_after, f"trust anchor {self.key_id!r} not_after")
        if self.revocation_reason is not None and (
            not isinstance(self.revocation_reason, str) or not self.revocation_reason
        ):
            raise SignatureError(f"trust anchor {self.key_id!r} revocation_reason must be a non-empty string")
        if not isinstance(self.key_id, str) or not self.key_id:
            raise SignatureError("trust anchor key_id must be a non-empty string")
        if not isinstance(self.alg, str) or not self.alg:
            raise SignatureError("trust anchor alg must be a non-empty string")
        object.__setattr__(self, "alg", self.alg.lower())
        try:
            base64.b64decode(self.pubkey_b64, validate=True)
        except (binascii.Error, ValueError, TypeError) as exc:
            raise SignatureError(f"trust anchor {self.key_id!r} pubkey_b64 is not valid base64") from exc

    @property
    def public_key(self) -> bytes:
        return base64.b64decode(self.pubkey_b64, validate=True)

    @classmethod
    def from_public_key(cls, key_id: str, alg: str, public_key: bytes) -> "TrustAnchor":
        return cls(key_id=key_id, alg=alg, pubkey_b64=base64.b64encode(bytes(public_key)).decode("ascii"))

    def lifecycle_problem(self, now: datetime) -> str | None:
        """return a fail-closed reason when this key is revoked or expired, else None."""

        if self.status == "revoked":
            reason = self.revocation_reason or "no revocation_reason recorded"
            return f"key_id {self.key_id!r} is revoked ({reason})"
        if self.not_after is not None and now >= parse_utc_timestamp(self.not_after, "not_after"):
            return f"key_id {self.key_id!r} expired at not_after {self.not_after}"
        return None


class TrustKeyring:
    """pinned trust anchors keyed by key_id, loaded out of band (never from the bundle)."""

    def __init__(self, anchors: Iterable[TrustAnchor] = ()) -> None:
        self._anchors: dict[str, TrustAnchor] = {}
        for anchor in anchors:
            self.add(anchor)

    def add(self, anchor: TrustAnchor) -> None:
        if anchor.key_id in self._anchors:
            raise SignatureError(f"duplicate trust anchor key_id {anchor.key_id!r}")
        self._anchors[anchor.key_id] = anchor

    def get(self, key_id: str) -> TrustAnchor | None:
        return self._anchors.get(key_id)

    def __len__(self) -> int:
        return len(self._anchors)

    @property
    def key_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._anchors))

    @classmethod
    def from_dict(cls, raw: Any) -> "TrustKeyring":
        if isinstance(raw, Mapping):
            items = raw.get("keys", raw.get("anchors"))
            if items is None:
                raise SignatureError("keyring object must contain 'keys'")
        elif isinstance(raw, list):
            items = raw
        else:
            raise SignatureError("keyring must be a JSON object or array")
        if not isinstance(items, list):
            raise SignatureError("keyring keys must be a JSON array")
        anchors = []
        for item in items:
            if not isinstance(item, Mapping):
                raise SignatureError("keyring entries must be JSON objects")
            anchors.append(
                TrustAnchor(
                    key_id=item.get("key_id"),  # type: ignore[arg-type]
                    alg=item.get("alg"),  # type: ignore[arg-type]
                    pubkey_b64=item.get("pubkey_b64"),  # type: ignore[arg-type]
                    status=item.get("status", "active"),
                    not_after=item.get("not_after"),
                    revocation_reason=item.get("revocation_reason"),
                )
            )
        return cls(anchors)

    @classmethod
    def from_file(cls, path: str | Path) -> "TrustKeyring":
        return cls.from_dict(loads_strict_json(Path(path).read_bytes()))


def _coerce_keyring(keyring: TrustKeyring | str | Path | Mapping[str, Any] | list[Any]) -> TrustKeyring:
    if isinstance(keyring, TrustKeyring):
        return keyring
    if isinstance(keyring, (str, Path)):
        return TrustKeyring.from_file(keyring)
    return TrustKeyring.from_dict(keyring)


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sign_manifest(
    manifest: BundleManifest,
    *,
    provider: SignatureProvider,
    private_key: bytes,
    key_id: str,
    created_at: str | None = None,
) -> BundleManifest:
    """append a signature over canonical_manifest_bytes(manifest) to manifest.signatures."""

    if not isinstance(manifest, BundleManifest):
        raise SignatureError("manifest must be a BundleManifest")
    payload = canonical_manifest_bytes(manifest)
    signature = provider.sign(payload, private_key)
    record = SignatureRecord(
        alg=provider.algorithm.lower(),
        key_id=key_id,
        sig_b64=base64.b64encode(signature).decode("ascii"),
        created_at=created_at or _utc_now(),
    )
    return manifest.with_signatures((*manifest.signatures, record))


@dataclass(frozen=True)
class SignatureVerification:
    ok: bool
    verified_algorithms: tuple[str, ...]
    verified_key_ids: tuple[str, ...]
    unsigned: bool
    errors: tuple[str, ...]
    warnings: tuple[dict[str, str], ...] = ()


def verify_manifest_signatures(
    manifest: BundleManifest | Mapping[str, Any],
    keyring: TrustKeyring | str | Path | Mapping[str, Any] | list[Any],
    *,
    policy: SignaturePolicy | None = None,
    providers: Mapping[str, SignatureProvider] | None = None,
    now: datetime | None = None,
) -> SignatureVerification:
    """verify manifest signatures against pinned anchors; never raises on a bad bundle."""

    policy = policy or SignaturePolicy()
    registry = dict(default_providers())
    if providers:
        registry.update({k.lower(): v for k, v in providers.items()})
    errors: list[str] = []
    warnings: list[dict[str, str]] = []
    verified_algs: list[str] = []
    verified_keys: list[str] = []
    check_time = now if now is not None else datetime.now(timezone.utc)
    if check_time.tzinfo is None:
        check_time = check_time.replace(tzinfo=timezone.utc)

    if isinstance(manifest, BundleManifest):
        raw = manifest.to_dict()
    elif isinstance(manifest, Mapping):
        raw = dict(manifest)
    else:
        return SignatureVerification(False, (), (), False, ("manifest must be an object",))

    try:
        anchors = _coerce_keyring(keyring)
    except (BundleError, OSError) as exc:
        return SignatureVerification(False, (), (), False, (f"trust keyring unusable: {exc}",))

    signatures = raw.get("signatures", [])
    if not isinstance(signatures, list):
        return SignatureVerification(False, (), (), False, ("signatures must be a JSON array",))

    if not signatures:
        if policy.allow_unsigned:
            return SignatureVerification(True, (), (), True, ())
        return SignatureVerification(False, (), (), True, ("unsigned bundle rejected (allow_unsigned is false)",))

    try:
        payload = canonical_manifest_bytes(raw)
    except BundleError as exc:
        return SignatureVerification(False, (), (), False, (f"manifest cannot be canonicalized: {exc}",))

    for index, item in enumerate(signatures):
        label = f"signatures[{index}]"
        if not isinstance(item, Mapping):
            errors.append(f"{label} must be a JSON object")
            continue
        alg = item.get("alg")
        key_id = item.get("key_id")
        sig_b64 = item.get("sig_b64")
        if not isinstance(alg, str) or not isinstance(key_id, str) or not isinstance(sig_b64, str):
            errors.append(f"{label} needs string alg, key_id, and sig_b64")
            continue
        alg = alg.lower()
        if alg not in policy.allowed_algorithms:
            errors.append(f"{label} algorithm {alg!r} is not allowed by policy")
            continue
        provider = registry.get(alg)
        if provider is None:
            errors.append(f"{label} no verifier available for algorithm {alg!r}")
            continue
        anchor = anchors.get(key_id)
        if anchor is None:
            errors.append(f"{label} key_id {key_id!r} is not a pinned trust anchor")
            continue
        if anchor.alg != alg:
            errors.append(f"{label} algorithm {alg!r} does not match pinned key algorithm {anchor.alg!r}")
            continue
        lifecycle = anchor.lifecycle_problem(check_time)
        if lifecycle is not None:
            errors.append(f"{label} {lifecycle}")
            continue
        try:
            signature = base64.b64decode(sig_b64, validate=True)
        except (binascii.Error, ValueError):
            errors.append(f"{label} sig_b64 is not valid base64")
            continue
        try:
            valid = provider.verify(payload, signature, anchor.public_key)
        except SignatureDependencyError:
            raise
        except Exception as exc:  # a backend error is a failed verification, never a pass
            errors.append(f"{label} verifier error: {exc}")
            continue
        if not valid:
            errors.append(f"{label} signature does not verify for key_id {key_id!r}")
            continue
        verified_algs.append(alg)
        verified_keys.append(key_id)
        if anchor.status == "deprecated":
            warnings.append(
                {
                    "code": "deprecated_key",
                    "key_id": key_id,
                    "message": f"{label} verified with deprecated key_id {key_id!r}; rotate to an active key",
                }
            )

    if not errors:
        present = set(verified_algs)
        for alg in policy.required_algorithms:
            if alg not in present:
                errors.append(f"required algorithm {alg!r} signature missing")
        if policy.mode == "dual_sig":
            if not present.intersection(CLASSICAL_ALGORITHMS):
                errors.append("dual_sig requires a valid classical signature")
            if not present.intersection(POST_QUANTUM_ALGORITHMS):
                errors.append("dual_sig requires a valid post-quantum signature")
        if not present:
            errors.append("no valid signature")

    return SignatureVerification(
        ok=not errors,
        verified_algorithms=tuple(verified_algs),
        verified_key_ids=tuple(verified_keys),
        unsigned=False,
        errors=tuple(errors),
        warnings=tuple(warnings) if not errors else (),
    )
