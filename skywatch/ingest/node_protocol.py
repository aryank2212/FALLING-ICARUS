"""Sensor node protocol: compact, signed JSON events.

    {
      "v": 1, "node_id": "phone-1", "seq": 42, "nonce": "9f1c...",
      "t": 1765000000.12,              # synced unix time of the loudness peak
      "time_source": "ntp|gps|server",
      "lat": 52.05, "lon": 5.15, "alt_m": 4, "pos_acc_m": 8,
      "audio": {"duration_s": 12.5, "snr_db": 14.2, "rms_dbfs": -31.0,
                "band_db": [..8 floats..],             # optional log band energies
                "class_probs": {"jet": 0.7, ...}},     # optional, if the node classifies locally
      "bearing_deg": 210.0,                            # optional (mic array / TDOA)
      "image_crop_b64": "...",                         # optional JPEG of the whole camera view, <= 64 KB
      "image_t": 1765000001.4,                         # when it was taken (default: t)
      "sig": "<hex HMAC-SHA256 of the canonical JSON without 'sig'>"
    }

Defences against spoofed or replayed nodes (see docs/threat_model.md):
HMAC with a per-node key that can be rotated and revoked (node_keys.py), timestamp window, nonce
cache, a sequence window that survives restarts, a per-node event rate cap, a position fence around
the node's pinned or first registered position, and strict type, size and range checks. A rejected
event changes no state.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import time
from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from ..geo import haversine_m
from ..models import ALL_CLASSES, AcousticEvent, Station
from .node_keys import MAX_SEQ, PLACEHOLDER_KEYS, NodeRegistry, RegistryError, ReplayWindow, key_fingerprint, valid_node_id

MAX_SKEW_S = 120.0
MAX_IMAGE_B64 = 90_000
MAX_IMAGE_LAG_S = 60.0
POSITION_FENCE_M = 500.0
MAX_PER_MIN = 60   # an event lasts at least 3 s, so an honest node sends at most 20 a minute


def canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps({k: v for k, v in payload.items() if k != "sig"}, sort_keys=True, separators=(",", ":")).encode()


def sign(payload: dict[str, Any], key: str) -> str:
    return hmac.new(key.encode(), canonical(payload), hashlib.sha256).hexdigest()


def load_keys() -> dict[str, list[str]]:
    """``$SKYWATCH_NODE_KEYS``: node:key pairs. List a node twice to accept two keys during a rotation."""
    out: dict[str, list[str]] = {}
    for pair in os.environ.get("SKYWATCH_NODE_KEYS", "").split(","):
        if ":" in pair:
            k, v = pair.split(":", 1)
            if v.strip():
                out.setdefault(k.strip(), []).append(v.strip())
    return out


def _number(v: Any, lo: float, hi: float) -> float | None:
    """``v`` as a float if it is a finite JSON number in [lo, hi], else None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or not math.isfinite(v):
        return None
    return float(v)


class NodeRejected(ValueError):
    pass


@dataclass
class NodeGateway:
    keys: Mapping[str, str | list[str]] = field(default_factory=load_keys)
    allow_unsigned: bool = field(default_factory=lambda: os.environ.get("SKYWATCH_ALLOW_UNSIGNED", "0") == "1")
    stations: dict[str, Station] = field(default_factory=dict)
    data_dir: Path | None = None   # holds the managed keys and the replay state; None = memory only
    max_per_min: int = MAX_PER_MIN
    _nonces: OrderedDict[tuple[str, str], float] = field(default_factory=OrderedDict)
    _recent: dict[str, deque[float]] = field(default_factory=dict)
    counter: int = 0
    log: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=1000))

    def __post_init__(self) -> None:
        d = Path(self.data_dir) if self.data_dir is not None else None
        self.registry = NodeRegistry(d / "keys" / "node_keys.json") if d else None
        self.replay = ReplayWindow(d / "node_replay.sqlite" if d else None)

    def _reject(self, node: str, why: str) -> NoReturn:
        self.log.append({"t": time.time(), "node_id": node, "accepted": False, "reason": why})
        raise NodeRejected(why)

    def _keys_for(self, node: str, now: float) -> list[str]:
        """Keys accepted for ``node`` now. Raises NodeRejected if it is revoked or the key file is damaged."""
        if self.registry is not None:
            try:
                entry = self.registry.nodes().get(node)
                if entry is not None:
                    if entry["revoked"]:
                        self._reject(node, "node was revoked")
                    return self.registry.active_keys(node, now)
            except RegistryError:
                self._reject(node, "node key file unreadable; all node events are refused")
        k = self.keys.get(node, [])
        keys = [k] if isinstance(k, str) else list(k)
        if any(x in PLACEHOLDER_KEYS for x in keys):
            self._reject(node, "the key is the published placeholder; set a real one (skywatch nodes add)")
        return keys

    def _matching_key(self, p: dict[str, Any], keys: list[str]) -> str | None:
        sig = p.get("sig")
        if not isinstance(sig, str) or not sig.isascii():
            return None
        return next((k for k in keys if hmac.compare_digest(sig, sign(p, k))), None)

    def authentic(self, p: Any, now: float | None = None) -> bool:
        """True if ``p`` is signed with a key its node may use now. Checks nothing else and changes no state."""
        if not isinstance(p, dict) or not valid_node_id(p.get("node_id")):
            return False
        try:
            return self._matching_key(p, self._keys_for(p["node_id"], time.time() if now is None else now)) is not None
        except NodeRejected:
            return False

    def verify(self, p: Any, now: float | None = None) -> tuple[AcousticEvent, Station]:
        now = time.time() if now is None else now
        if not isinstance(p, dict):
            self._reject("", "the event must be a JSON object")
        node = p.get("node_id")
        if p.get("v") != 1:
            self._reject(str(node)[:64], "unsupported protocol version")
        if not isinstance(node, str) or not valid_node_id(node):
            self._reject(str(node)[:64], "bad node_id")
        keys = self._keys_for(node, now)
        if keys or (self.registry is not None and node in self.registry.nodes()):
            key = self._matching_key(p, keys)
            if key is None:
                self._reject(node, "bad signature")
            key_id = key_fingerprint(key)
        elif self.allow_unsigned:
            key_id = "unsigned"
        else:
            self._reject(node, "unknown node (no key) and unsigned events are disabled")
        t, lat, lon = _number(p.get("t"), 0, 1e11), _number(p.get("lat"), -90, 90), _number(p.get("lon"), -180, 180)
        if t is None or lat is None or lon is None:
            self._reject(node, "missing/invalid t, lat or lon")
        if abs(now - t) > MAX_SKEW_S:
            self._reject(node, f"timestamp outside +-{MAX_SKEW_S:.0f} s window (replay or bad clock)")
        alt = _number(p.get("alt_m") if p.get("alt_m") is not None else 0, -500, 9000)
        if alt is None:
            self._reject(node, "bad altitude")
        nonce = p.get("nonce")
        if not isinstance(nonce, str) or not 0 < len(nonce) <= 64 or (node, nonce) in self._nonces:
            self._reject(node, "missing or reused nonce (replay)")
        seq = p.get("seq", 0)
        if isinstance(seq, bool) or not isinstance(seq, int) or not 0 <= seq <= MAX_SEQ:
            self._reject(node, "bad sequence number")
        if not self.replay.fresh(node, key_id, seq):
            self._reject(node, "repeated or too old sequence number (replay)")
        recent = self._recent.get(node, deque())
        if sum(now - x < 60 for x in recent) >= self.max_per_min:
            self._reject(node, f"node is sending too fast (more than {self.max_per_min} events a minute)")
        pin = self.registry.nodes().get(node) if self.registry is not None else None
        if pin and pin.get("lat") is not None and haversine_m(pin["lat"], pin["lon"], lat, lon) > POSITION_FENCE_M:
            self._reject(node, f"node moved > {POSITION_FENCE_M:.0f} m from its pinned position")
        st = self.stations.get(node)
        if st and haversine_m(st.lat, st.lon, lat, lon) > POSITION_FENCE_M:
            self._reject(node, f"node moved > {POSITION_FENCE_M:.0f} m from its registered position")
        audio = p.get("audio") or {}
        if not isinstance(audio, dict):
            self._reject(node, "audio must be an object")
        snr = _number(audio.get("snr_db", 10.0), -200, 200)
        duration = _number(audio.get("duration_s", 5.0), 0, 86_400)
        if snr is None or duration is None:
            self._reject(node, "bad audio.snr_db or audio.duration_s")
        probs = audio.get("class_probs")
        if probs is not None:
            if not isinstance(probs, dict) or any(k not in ALL_CLASSES for k in probs) or \
                    any(_number(v, 0, 1) is None for v in probs.values()) or \
                    not 0.9 <= sum(probs.values()) <= 1.1:
                self._reject(node, "class_probs must map known classes to probabilities summing to 1")
        else:
            from ..perception.audio_classifier import classify_bands
            bands = audio.get("band_db")
            if not (isinstance(bands, list) and len(bands) == 8 and all(_number(b, -1000, 1000) is not None for b in bands)):
                self._reject(node, "need audio.class_probs or 8 audio.band_db values")
            probs = classify_bands(bands)
        img = p.get("image_crop_b64")
        if img is not None and (not isinstance(img, str) or len(img) > MAX_IMAGE_B64):
            self._reject(node, "image crop too large")
        image_t = _number(p.get("image_t", t), t - MAX_IMAGE_LAG_S, t + MAX_IMAGE_LAG_S)
        if image_t is None:
            self._reject(node, f"image_t must be within {MAX_IMAGE_LAG_S:.0f} s of t")
        brg = p.get("bearing_deg")
        if brg is not None and (_number(brg, 0, 360) is None or brg == 360):
            self._reject(node, "bad bearing")

        # accepted: commit replay state, on disk before the event is used
        self.replay.commit(node, key_id, seq)
        self._nonces[(node, nonce)] = now
        while len(self._nonces) > 10_000:
            self._nonces.popitem(last=False)
        self._recent[node] = deque([*(x for x in recent if now - x < 60), now])
        if st is None:
            st = Station(node, lat, lon, alt, has_bearing=brg is not None)
            self.stations[node] = st  # trust on first use; see threat model
        self.counter += 1
        # node id + sequence number: unique per node and across restarts, unlike a server-side counter
        ev = AcousticEvent(
            event_id=f"{node}-{seq}", node_id=node, t_obs=t,
            class_probs={k: float(v) for k, v in probs.items()},
            snr_db=snr, duration_s=duration,
            bearing_deg=float(brg) if brg is not None else None, image_crop_b64=img,
            camera={"t": image_t} if img is not None else None)
        self.log.append({"t": now, "node_id": node, "accepted": True, "event_id": ev.event_id})
        return ev, st
