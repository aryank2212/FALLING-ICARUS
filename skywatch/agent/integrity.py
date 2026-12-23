"""Report integrity: an evidence hash chain and Ed25519 report signatures.

* Hash chain (chain of custody): every logged source stores the hash of the previous
  source, in the order evidence was collected. Changing, removing or reordering any
  source breaks every later link.
* Signature: the whole report (including the chain head) is signed with Ed25519. The
  public key and a short key id travel with the report; trust in a key is a separate
  decision (pass the keys you trust to verify_report).

Analyst verdicts are stored beside the report, never inside it, so a human decision
never invalidates the agent's signed record.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

GENESIS = "0" * 64
SOURCE_FIELDS = ("source_id", "tool", "args", "grade", "timestamp", "data", "origin", "injection_suspected", "prev_hash")


def canonical(obj: Any) -> bytes:
    """Deterministic JSON: sorted keys, no whitespace. Stable across a JSON round trip."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def source_hash(src: dict[str, Any]) -> str:
    return hashlib.sha256(canonical({k: src.get(k) for k in SOURCE_FIELDS})).hexdigest()


def verify_chain(sources: dict[str, dict[str, Any]] | list[dict[str, Any]], head: str | None) -> dict[str, Any]:
    items = list(sources.values()) if isinstance(sources, dict) else list(sources)
    prev = GENESIS
    for i, s in enumerate(items):
        if s.get("prev_hash") != prev:
            return {"valid": False, "broken_at": s.get("source_id", i), "reason": "link to previous source does not match"}
        h = source_hash(s)
        if s.get("hash") != h:
            return {"valid": False, "broken_at": s.get("source_id", i), "reason": "source content was altered"}
        prev = h
    if head is not None and head != prev:
        return {"valid": False, "broken_at": None, "reason": "chain head does not match the last source (sources removed?)"}
    return {"valid": True, "length": len(items), "head": prev}


# ------------------------------------------------------------------ keys
def key_id(pub: Ed25519PublicKey) -> str:
    raw = pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return hashlib.sha256(raw).hexdigest()[:16]


def public_b64(pub: Ed25519PublicKey) -> str:
    return base64.b64encode(pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()


def load_or_create_key(path: str | Path) -> Ed25519PrivateKey:
    """PEM private key at `path`, created with 0600 permissions if missing. Never commit it."""
    p = Path(path)
    if p.exists():
        key = serialization.load_pem_private_key(p.read_bytes(), password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError(f"{p} is not an Ed25519 private key")
        return key
    p.parent.mkdir(parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(pem)
    return key


def default_key_path() -> Path:
    from ..config import data_dir, setting
    return Path(setting("SKYWATCH_SIGNING_KEY_FILE", f"{data_dir()}/keys/report_signing.pem"))


# ------------------------------------------------------------------ sign / verify
def _payload(report: dict[str, Any]) -> bytes:
    return canonical({k: v for k, v in report.items() if k != "signature"})


def sign_report(report: dict[str, Any], key: Ed25519PrivateKey) -> dict[str, Any]:
    """Return a copy of the report dict with `signed_at` and an Ed25519 `signature` added."""
    out = {k: v for k, v in report.items() if k != "signature"}
    out["signed_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    pub = key.public_key()
    out["signature"] = {"alg": "Ed25519", "key_id": key_id(pub), "public_key": public_b64(pub),
                        "value": base64.b64encode(key.sign(_payload(out))).decode()}
    return out


def verify_report(report: dict[str, Any], trusted_public_keys: list[str] | None = None) -> dict[str, Any]:
    """Check chain and signature. `trusted` is True only if the signing key is in trusted_public_keys."""
    chain = verify_chain(report.get("sources", {}), report.get("evidence_chain_head"))
    sig = report.get("signature")
    res: dict[str, Any] = {"chain": chain, "signed": bool(sig), "signature_valid": False, "key_id": None, "trusted": False}
    if sig:
        try:
            raw = base64.b64decode(sig["public_key"], validate=True)
            pub = Ed25519PublicKey.from_public_bytes(raw)
            pub.verify(base64.b64decode(sig["value"], validate=True), _payload(report))
            res["signature_valid"] = True
        except (InvalidSignature, ValueError, KeyError, TypeError):
            res["signature_valid"] = False
        else:
            res["key_id"] = key_id(pub)
            res["trusted"] = bool(trusted_public_keys and sig["public_key"] in trusted_public_keys)
    # Unsigned is never "valid": whoever rewrites a report can also recompute its chain.
    res["valid"] = chain["valid"] and res["signature_valid"]
    if not sig:
        res["reason"] = "report is not signed"
    return res
