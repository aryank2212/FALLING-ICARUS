"""Sensor-node keys that can be rotated and revoked, and replay state that survives restarts.

``NodeRegistry`` is ``<data_dir>/keys/node_keys.json`` (mode 0600), managed with ``skywatch nodes``.
A running dashboard notices changes, so rotating or revoking a key needs no restart. After a rotation
the old key keeps working for a grace period, so a node can be re-keyed without losing events. A node
listed here ignores any key for it in ``$SKYWATCH_NODE_KEYS``. If the file cannot be read, every node
event is refused: falling back to older keys could bring a revoked one back.

``ReplayWindow`` remembers, per node and key, the newest sequence number and which of the 64 below it
were seen (the scheme IPsec uses). Late and out-of-order events pass once; anything older is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import time
from pathlib import Path
from typing import Any

PLACEHOLDER_KEYS = {"change-me", "changeme", "change-me-to-a-long-random-string"}   # published in this repo, so never secret
MIN_KEY_LEN = 16
WINDOW = 64
MAX_SEQ = 2**53   # largest integer a JavaScript node can count to exactly


def valid_node_id(node: Any) -> bool:
    return isinstance(node, str) and 0 < len(node) <= 64 and node.replace("-", "").replace("_", "").isalnum()


def key_fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:12]


class RegistryError(RuntimeError):
    """The key file is damaged or the request does not make sense."""


class NodeRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._stamp: tuple[int, int, int] | None = None
        self._nodes: dict[str, dict[str, Any]] = {}

    def nodes(self) -> dict[str, dict[str, Any]]:
        """Current entries, re-read when the file changed. Raises RegistryError if it is damaged."""
        try:
            st = self.path.stat()
        except FileNotFoundError:
            if self._stamp is not None:
                raise RegistryError(f"{self.path} disappeared") from None
            return {}
        except OSError as e:
            raise RegistryError(f"cannot read {self.path}: {type(e).__name__}") from None
        stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
        if stamp != self._stamp:
            try:
                d = json.loads(self.path.read_text())
                nodes = d["nodes"]
                if d["version"] != 1:
                    raise ValueError("unknown version")
                for n in nodes.values():
                    for k in n["keys"]:
                        if not isinstance(k["key"], str) or not isinstance(k["expires"], (int, float, type(None))):
                            raise ValueError("bad key entry")
                    if not isinstance(n["revoked"], bool):
                        raise ValueError("bad revoked flag")
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                raise RegistryError(f"{self.path} is damaged ({type(e).__name__})") from None
            self._nodes, self._stamp = nodes, stamp
        return self._nodes

    def active_keys(self, node: str, now: float | None = None) -> list[str]:
        """Keys accepted at ``now``, newest first."""
        now = time.time() if now is None else now
        n = self.nodes().get(node)
        if n is None or n["revoked"]:
            return []
        return [k["key"] for k in reversed(n["keys"]) if k["expires"] is None or k["expires"] > now]

    def _save(self, nodes: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{secrets.token_hex(4)}")
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            json.dump({"version": 1, "nodes": nodes}, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(self.path)

    def add(self, node: str, key: str | None = None, lat: float | None = None, lon: float | None = None) -> str:
        if not valid_node_id(node):
            raise RegistryError("node id: 1-64 letters, digits, - and _")
        if (lat is None) != (lon is None):
            raise RegistryError("give both --lat and --lon, or neither")
        if lat is not None and lon is not None and not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise RegistryError("position out of range")
        nodes = dict(self.nodes())
        if node in nodes and not nodes[node]["revoked"]:
            raise RegistryError(f"{node} already exists; use rotate")
        key = self._check_key(key, nodes.get(node))
        nodes[node] = {"keys": [{"key": key, "created": round(time.time()), "expires": None}],
                       "revoked": False, "lat": lat, "lon": lon}
        self._save(nodes)
        return key

    def rotate(self, node: str, key: str | None = None, grace_s: float = 86_400) -> str:
        nodes, now = dict(self.nodes()), time.time()
        if node not in nodes or nodes[node]["revoked"]:
            raise RegistryError(f"no active node {node}; use add")
        if not 0 <= grace_s < float("inf"):
            raise RegistryError("the grace period cannot be negative")
        n = nodes[node]
        key = self._check_key(key, n)
        keep = [{**k, "expires": min(now + grace_s, k["expires"] if k["expires"] is not None else float("inf"))}
                for k in n["keys"] if k["expires"] is None or k["expires"] > now]
        nodes[node] = {**n, "keys": [*keep, {"key": key, "created": round(now), "expires": None}]}
        self._save(nodes)
        return key

    def revoke(self, node: str) -> None:
        """Refuse the node from now on, including any key it has in the environment."""
        if not valid_node_id(node):
            raise RegistryError("node id: 1-64 letters, digits, - and _")
        nodes = dict(self.nodes())
        nodes[node] = {**nodes.get(node, {"lat": None, "lon": None}), "keys": [], "revoked": True}
        self._save(nodes)

    @staticmethod
    def _check_key(key: str | None, entry: dict[str, Any] | None) -> str:
        if key is None:
            return secrets.token_urlsafe(24)
        if len(key) < MIN_KEY_LEN or key != key.strip():
            raise RegistryError(f"a node key needs at least {MIN_KEY_LEN} characters and no spaces around it")
        if key in PLACEHOLDER_KEYS:
            raise RegistryError("that is the published placeholder key")
        if entry and any(k["key"] == key for k in entry["keys"]):
            raise RegistryError("that is already this node's key")
        return key


class ReplayWindow:
    def __init__(self, path: str | Path | None = None):
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path) if path is not None else ":memory:", check_same_thread=False, isolation_level=None)
        self.db.execute("CREATE TABLE IF NOT EXISTS seen (node TEXT, key TEXT, top INTEGER NOT NULL, mask TEXT NOT NULL, "
                        "PRIMARY KEY (node, key))")

    def _next(self, node: str, key: str, seq: int) -> tuple[int, int] | None:
        """(top, mask) after accepting ``seq``; bit i of mask means top - i was seen. None = replay."""
        row = self.db.execute("SELECT top, mask FROM seen WHERE node = ? AND key = ?", (node, key)).fetchone()
        if row is None:
            return seq, 1
        top, mask = int(row[0]), int(row[1], 16)
        if seq > top:
            shift = seq - top
            return seq, ((mask << shift) | 1) & (2**WINDOW - 1) if shift < WINDOW else 1
        back = top - seq
        if back >= WINDOW or mask >> back & 1:
            return None
        return top, mask | 1 << back

    def fresh(self, node: str, key: str, seq: int) -> bool:
        return self._next(node, key, seq) is not None

    def commit(self, node: str, key: str, seq: int) -> None:
        nxt = self._next(node, key, seq)
        if nxt is not None:
            self.db.execute("INSERT OR REPLACE INTO seen VALUES (?,?,?,?)", (node, key, nxt[0], f"{nxt[1]:x}"))
