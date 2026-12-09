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
      "image_crop_b64": "...",                         # optional JPEG crop, <= 64 KB
      "sig": "<hex HMAC-SHA256 of the canonical JSON without 'sig'>"
    }

Defences against spoofed or replayed nodes (see docs/threat_model.md):
HMAC with a per-node key, timestamp window, nonce cache, monotonic sequence,
position fence around the node's first registered position, and strict size/range checks.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, NoReturn

from ..geo import haversine_m
from ..models import ALL_CLASSES, AcousticEvent, Station

MAX_SKEW_S = 120.0
MAX_IMAGE_B64 = 90_000
POSITION_FENCE_M = 500.0


def canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps({k: v for k, v in payload.items() if k != "sig"}, sort_keys=True, separators=(",", ":")).encode()


def sign(payload: dict[str, Any], key: str) -> str:
    return hmac.new(key.encode(), canonical(payload), hashlib.sha256).hexdigest()


def load_keys() -> dict[str, str]:
    out = {}
    for pair in os.environ.get("SKYWATCH_NODE_KEYS", "").split(","):
        if ":" in pair:
            k, v = pair.split(":", 1)
            out[k.strip()] = v.strip()
    return out


class NodeRejected(ValueError):
    pass


@dataclass
class NodeGateway:
    keys: dict[str, str] = field(default_factory=load_keys)
    allow_unsigned: bool = field(default_factory=lambda: os.environ.get("SKYWATCH_ALLOW_UNSIGNED", "0") == "1")
    stations: dict[str, Station] = field(default_factory=dict)
    _nonces: OrderedDict = field(default_factory=OrderedDict)
    _seq: dict[str, int] = field(default_factory=dict)
    counter: int = 0
    log: list[dict[str, Any]] = field(default_factory=list)

    def _reject(self, node: str, why: str) -> NoReturn:
        self.log.append({"t": time.time(), "node_id": node, "accepted": False, "reason": why})
        raise NodeRejected(why)

    def verify(self, p: dict[str, Any], now: float | None = None) -> tuple[AcousticEvent, Station]:
        now = time.time() if now is None else now
        node = str(p.get("node_id", ""))[:64]
        if p.get("v") != 1:
            self._reject(node, "unsupported protocol version")
        if not node or not node.replace("-", "").replace("_", "").isalnum():
            self._reject(node, "bad node_id")
        key = self.keys.get(node)
        if key:
            if not hmac.compare_digest(str(p.get("sig", "")), sign(p, key)):
                self._reject(node, "bad signature")
        elif not self.allow_unsigned:
            self._reject(node, "unknown node (no key) and unsigned events are disabled")
        try:
            t, lat, lon = float(p["t"]), float(p["lat"]), float(p["lon"])
        except (KeyError, TypeError, ValueError):
            self._reject(node, "missing/invalid t, lat or lon")
        if abs(now - t) > MAX_SKEW_S:
            self._reject(node, f"timestamp outside +-{MAX_SKEW_S:.0f} s window (replay or bad clock)")
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            self._reject(node, "position out of range")
        nonce = str(p.get("nonce", ""))[:64]
        if not nonce or nonce in self._nonces:
            self._reject(node, "missing or reused nonce (replay)")
        seq = int(p.get("seq", 0))
        if seq <= self._seq.get(node, -1):
            self._reject(node, "non-increasing sequence number (replay)")
        st = self.stations.get(node)
        if st and haversine_m(st.lat, st.lon, lat, lon) > POSITION_FENCE_M:
            self._reject(node, f"node moved > {POSITION_FENCE_M:.0f} m from its registered position")
        audio = p.get("audio") or {}
        if not isinstance(audio, dict):
            self._reject(node, "audio must be an object")
        probs = audio.get("class_probs")
        if probs is not None:
            if not isinstance(probs, dict) or any(k not in ALL_CLASSES for k in probs) or \
                    any(not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in probs.values()) or \
                    not 0.9 <= sum(probs.values()) <= 1.1:
                self._reject(node, "class_probs must map known classes to probabilities summing to 1")
        else:
            from ..perception.audio_classifier import classify_bands
            bands = audio.get("band_db")
            if not (isinstance(bands, list) and len(bands) == 8 and all(isinstance(b, (int, float)) for b in bands)):
                self._reject(node, "need audio.class_probs or 8 audio.band_db values")
            probs = classify_bands(bands)
        img = p.get("image_crop_b64")
        if img is not None and (not isinstance(img, str) or len(img) > MAX_IMAGE_B64):
            self._reject(node, "image crop too large")
        brg = p.get("bearing_deg")
        if brg is not None and not (isinstance(brg, (int, float)) and 0 <= brg < 360):
            self._reject(node, "bad bearing")

        # accepted: commit replay state
        self._nonces[nonce] = now
        while len(self._nonces) > 10_000:
            self._nonces.popitem(last=False)
        self._seq[node] = seq
        if st is None:
            st = Station(node, lat, lon, float(p.get("alt_m", 0) or 0), has_bearing=brg is not None)
            self.stations[node] = st  # trust on first use; see threat model
        self.counter += 1
        ev = AcousticEvent(
            event_id=f"{node}-live-{self.counter:05d}", node_id=node, t_obs=t,
            class_probs={k: float(v) for k, v in probs.items()},
            snr_db=float(audio.get("snr_db", 10.0)), duration_s=float(audio.get("duration_s", 5.0)),
            bearing_deg=float(brg) if brg is not None else None, image_crop_b64=img)
        self.log.append({"t": now, "node_id": node, "accepted": True, "event_id": ev.event_id})
        return ev, st
