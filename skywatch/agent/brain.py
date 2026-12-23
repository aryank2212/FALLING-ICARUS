"""Brain interface: the swappable reasoning model behind the investigator.

* GeminiBrain:   Gemini API (free tier), native function calling.
* OllamaBrain:   local model via Ollama (e.g. qwen2.5 / qwen3; use a tool-calling model).
* ScriptedBrain: deterministic, offline, no model. Runs the same tools and the
                 same report contract, so the demo and the tests need no API key.

The brain receives structured detections and tool results, never raw video or audio.
Conversation history is provider-neutral:
  {"role": "user", "text": str}
  {"role": "assistant", "text": str | None, "tool_calls": [ToolCall], "raw": provider-specific}
  {"role": "tool", "call_id": str, "name": str, "content": dict}
"""

from __future__ import annotations

import json
import os
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from .budget import BUDGET_EXHAUSTED


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class BrainTurn:
    text: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: Any = None


class Brain(ABC):
    name = "abstract"

    @abstractmethod
    def next(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BrainTurn: ...


def _post_with_retry(client: httpx.Client, url: str, retries: int = 4, **kw: Any) -> httpx.Response:
    delay = 2.0
    for attempt in range(retries + 1):
        r = client.post(url, **kw)
        if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
            time.sleep(delay)
            delay *= 2
            continue
        r.raise_for_status()
        return r
    raise RuntimeError("unreachable")


DEFAULT_GEMINI_MODELS = "gemini-4-hydrogen,gemini-pro-latest,gemini-3.8-flash"
# Documented Gemini sentinel for replaying function calls whose thought signature came
# from a different model (signatures are model-specific).
SKIP_SIGNATURE = "skip_thought_signature_validator"


class ModelUnavailable(Exception):
    pass


class GeminiBrain(Brain):
    """Gemini with an ordered fallback chain (GEMINI_MODEL may be comma-separated).

    A model that is out of quota (long retryDelay), removed, or failing is skipped
    for the rest of the investigation; short rate-limit waits are retried in place.
    The report's brain name lists every model that actually answered.
    """
    name = "gemini"

    def __init__(self, model: str | None = None, api_key: str | None = None, temperature: float | None = None):
        spec = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODELS
        self.models = [m.strip() for m in spec.split(",") if m.strip()]
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set (put it in .env, never in code)")
        # Gemini 3+ is tuned for its default temperature (1.0); lower values can cause
        # looping, so we only send one when explicitly configured.
        t = temperature if temperature is not None else os.environ.get("GEMINI_TEMPERATURE")
        self.temperature = float(t) if t not in (None, "") else None
        self.client = httpx.Client(timeout=180.0)
        self.dead: set[str] = set()
        self.used: list[str] = []
        self.name = "gemini:unanswered"  # becomes the model(s) that actually answered; reports must not claim otherwise

    @staticmethod
    def _image_parts(images: list[dict[str, str]]) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        for im in images or []:
            parts.append({"text": f"[image {im.get('label', '')}]"})
            parts.append({"inlineData": {"mimeType": im.get("mime", "image/jpeg"), "data": im["b64"]}})
        return parts

    def _contents(self, history: list[dict[str, Any]], model: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        pending_fr: list[dict[str, Any]] = []
        pending_img: list[dict[str, str]] = []

        def flush() -> None:
            if pending_fr:
                # function responses first, then any images the tools returned
                out.append({"role": "user", "parts": pending_fr + self._image_parts(pending_img)})
                pending_fr.clear()
                pending_img.clear()

        for m in history:
            if m["role"] == "tool":
                pending_fr.append({"functionResponse": {"name": m["name"], "response": m["content"]}})
                pending_img.extend(m.get("images", []))
                continue
            flush()
            if m["role"] == "user":
                out.append({"role": "user", "parts": [{"text": m["text"]}] + self._image_parts(m.get("images", []))})
            elif m["role"] == "assistant":
                raw = m.get("raw") or {}
                parts = raw.get("parts") if isinstance(raw, dict) else None
                if not (parts and raw.get("model") == model):
                    parts = ([{"text": m["text"]}] if m.get("text") else []) + \
                            [{"functionCall": {"name": c.name, "args": c.args}, "thoughtSignature": SKIP_SIGNATURE}
                             for c in m.get("tool_calls", [])]
                out.append({"role": "model", "parts": parts or [{"text": "(no text)"}]})
        flush()
        return out

    def _call(self, model: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(4):
            r = self.client.post(url, json=body, headers={"x-goog-api-key": self.api_key})
            if r.status_code == 200:
                return r.json()
            if r.status_code in (404, 403):
                raise ModelUnavailable(f"{model}: HTTP {r.status_code}")
            if r.status_code == 429:
                delay = 0.0
                try:
                    for d in r.json()["error"].get("details", []):
                        if "retryDelay" in d:
                            delay = float(str(d["retryDelay"]).rstrip("s"))
                except (KeyError, TypeError, ValueError):  # malformed error body: use plain backoff
                    delay = 0.0
                if delay > 30 or attempt == 3:
                    raise ModelUnavailable(f"{model}: quota exhausted (retry in {delay:.0f}s)")
                time.sleep(max(delay, 2.0 * 2 ** attempt))
                continue
            if r.status_code >= 500 and attempt < 3:
                time.sleep(2.0 * 2 ** attempt)
                continue
            if r.status_code >= 500:
                raise ModelUnavailable(f"{model}: HTTP {r.status_code}")
            r.raise_for_status()
        raise ModelUnavailable(f"{model}: retries exhausted")

    def next(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BrainTurn:
        errors = []
        for model in self.models:
            if model in self.dead:
                continue
            body: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": self._contents(history, model),
                "tools": [{"functionDeclarations": tools}],
            }
            if self.temperature is not None:
                body["generationConfig"] = {"temperature": self.temperature}
            try:
                j = self._call(model, body)
            except ModelUnavailable as e:
                self.dead.add(model)
                errors.append(str(e))
                continue
            if model not in self.used:
                self.used.append(model)
            self.name = "gemini:" + "+".join(self.used)
            cands = j.get("candidates") or []
            if not cands:
                return BrainTurn(text=f"[gemini returned no candidates: {json.dumps(j.get('promptFeedback', {}))[:200]}]")
            parts = cands[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought")) or None
            calls = [ToolCall(uuid.uuid4().hex[:8], p["functionCall"]["name"], p["functionCall"].get("args", {}) or {})
                     for p in parts if "functionCall" in p]
            return BrainTurn(text, calls, raw={"model": model, "parts": parts})
        raise RuntimeError("no Gemini model available: " + "; ".join(errors))


class OllamaBrain(Brain):
    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None):
        self.model = model or os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.client = httpx.Client(timeout=300.0)
        self.name = "ollama:unanswered"  # set to the model once it has actually answered

    def next(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BrainTurn:
        msgs: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in history:
            if m["role"] == "user":
                um: dict[str, Any] = {"role": "user", "content": m["text"]}
                if m.get("images"):
                    um["images"] = [im["b64"] for im in m["images"]]  # used by vision models (e.g. qwen2.5vl)
                msgs.append(um)
            elif m["role"] == "assistant":
                msgs.append({"role": "assistant", "content": m.get("text") or "",
                             "tool_calls": [{"function": {"name": c.name, "arguments": c.args}} for c in m.get("tool_calls", [])]})
            elif m["role"] == "tool":
                msgs.append({"role": "tool", "content": json.dumps(m["content"]), "tool_name": m["name"]})
                if m.get("images"):
                    msgs.append({"role": "user", "content": "Images returned by " + m["name"] + ": "
                                 + ", ".join(im["label"] for im in m["images"]),
                                 "images": [im["b64"] for im in m["images"]]})
        body = {"model": self.model, "messages": msgs, "stream": False, "options": {"temperature": 0.2},
                "tools": [{"type": "function", "function": t} for t in tools]}
        r = _post_with_retry(self.client, f"{self.host}/api/chat", json=body)
        msg = r.json().get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            f = c.get("function", {})
            args = f.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(uuid.uuid4().hex[:8], f.get("name", ""), args))
        self.name = f"ollama:{self.model}"
        return BrainTurn(msg.get("content") or None, calls)


class ScriptedBrain(Brain):
    """Deterministic investigator. Follows plan -> collect -> analyse -> disconfirm -> report
    with fixed heuristics. It is a baseline and a test double, not a substitute for judgement."""
    name = "scripted"

    def __init__(self) -> None:
        self._plan: list[ToolCall] | None = None

    def _results(self, history: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for m in history:
            if m["role"] == "tool":
                out.setdefault(m["name"], []).append(m["content"])
        return out

    def next(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BrainTurn:
        env = json.loads(history[0]["text"].split("INCIDENT_JSON:", 1)[1])
        inc = {**env["data"], "source_id": env["source_id"]}
        if self._plan is None:
            i = inc["incident"]
            t0, t1 = i["t_first"] - 600, i["t_last"] + 300
            plan = [ToolCall(f"e{k}", "event_details", {"event_id": e}) for k, e in enumerate(i["event_ids"][:3])]
            plan += [ToolCall("a", "adsb_history", {"t_start": t0, "t_end": t1, "lat": i["lat"], "lon": i["lon"], "radius_km": 25}),
                     ToolCall("n", "neighbour_coverage", {"t": i["t_first"], "window_s": 240}),
                     ToolCall("w", "weather", {"lat": i["lat"], "lon": i["lon"], "t": i["t_first"]}),
                     ToolCall("o", "osm_nearby", {"lat": i["lat"], "lon": i["lon"], "radius_m": 5000})]
            plan += [ToolCall(f"h{k}", "node_health", {"node_id": n}) for k, n in enumerate(i["node_ids"])]
            self._plan = plan
        done = {m["call_id"] for m in history if m["role"] == "tool"}
        pending = [c for c in self._plan if c.id not in done]
        res = self._results(history)
        if BUDGET_EXHAUSTED in system:  # the loop will run no more tools: report what we have
            return BrainTurn("Budget exhausted; submitting with the evidence collected.",
                             [ToolCall("r", "submit_report", self._compose(inc, res))])
        # after ADS-B history: check plausibility of the nearest aircraft (could a spoofed track hide the source?)
        if not pending and "gnss_plausibility" not in res:
            ac = (res.get("adsb_history") or [{}])[0].get("data", {}).get("aircraft", [])
            if ac:
                c = ToolCall("g", "gnss_plausibility", {"icao24": ac[0]["icao24"]})
                self._plan.append(c)
                return BrainTurn("Checking whether the nearest ADS-B track is physically plausible.", [c])
        if pending:  # the plan's lookups are independent: request them together so the loop runs them in parallel
            return BrainTurn(None, pending)
        return BrainTurn("Submitting report.", [ToolCall("r", "submit_report", self._compose(inc, res))])

    def _compose(self, inc: dict[str, Any], res: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        # only results that arrived (a call can fail, time out, or be refused once the budget is spent)
        res = {k: [r for r in v if "data" in r and "source_id" in r] for k, v in res.items()}
        i = inc["incident"]
        src_fusion = inc["source_id"]
        ev = [r for r in res.get("event_details", [])]
        ev_src = [r["source_id"] for r in ev]
        adsb = (res.get("adsb_history") or [{}])[0]
        wx = (res.get("weather") or [{}])[0]
        osm = (res.get("osm_nearby") or [{}])[0]
        cov = (res.get("neighbour_coverage") or [{}])[0]
        gnss = res.get("gnss_plausibility")
        gn = gnss[0] if gnss else None
        health = res.get("node_health", [])
        cls = i["acoustic_class"]
        claims, hyps, timeline, openq = [], [], [], []

        for r in ev:
            d = r["data"]
            e, f = d["event"], d["fusion"] or {}
            timeline.append({"t": e["t_obs"], "text": f"{e['node_id']} heard a sound classified '{f.get('acoustic_class', '?')}' "
                             f"(aircraft probability {f.get('p_aircraft', 0):.2f}, SNR {e['snr_db']} dB)", "source_ids": [r["source_id"]]})
            best = (f.get("candidates") or [None])[0]
            if best:
                claims.append({"text": f"Best ADS-B candidate for {e['event_id']} was {best['icao24']} ({best['callsign'] or 'no callsign'}) "
                               f"with posterior {best['posterior']:.2f}; timing residual {best['dt_s']} s vs sigma {best['sigma_t_s']} s "
                               f"at CPA range {best['cpa_range_m'] / 1000:.1f} km.", "source_ids": [r["source_id"]], "confidence": 0.9})
            else:
                claims.append({"text": f"No ADS-B track was within candidate range of {e['node_id']} for {e['event_id']}.",
                               "source_ids": [r["source_id"]], "confidence": 0.9})

        aircraft = adsb.get("data", {}).get("aircraft", [])
        if adsb:
            claims.append({"text": f"{len(aircraft)} ADS-B aircraft were within 25 km during the window; nearest "
                           + (f"{aircraft[0]['icao24']} at {aircraft[0]['closest_km']} km, {aircraft[0]['alt_m']} m." if aircraft else "none."),
                           "source_ids": [adsb["source_id"]], "confidence": 0.85})
        best_post = max((((r["data"]["fusion"] or {}).get("candidates") or [{"posterior": 0}])[0]["posterior"] for r in ev), default=0)

        # H1: non-cooperative source of the acoustic class. Confidence is limited by how
        # sure the acoustics are (p_aircraft) and by SNR; corroboration helps but birds at
        # two nodes can also look like one drone, so it is capped well below certainty.
        pas = [(r["data"]["fusion"] or {}).get("p_aircraft", 0.5) for r in ev] or [0.5]
        snrs = [r["data"]["event"]["snr_db"] for r in ev] or [10.0]
        mean_pa = sum(pas) / len(pas)
        snr_factor = min(1.0, max(0.4, max(snrs) / 15.0))
        conf_h1 = min(0.8, i["max_p_unknown"] * mean_pa * snr_factor * (1.2 if i["corroborated"] else 0.9))
        hyps.append({"label": f"Non-cooperative {cls} (no ADS-B)", "status": "supported" if conf_h1 >= 0.5 else "open",
                     "confidence": round(conf_h1, 2),
                     "reasoning": f"Acoustic class '{cls}', p_unknown {i['max_p_unknown']:.2f}"
                     + (", heard at multiple nodes consistent with one moving source." if i["corroborated"] else ", single node only."),
                     "source_ids": [src_fusion] + ev_src})
        # H2: misattributed ADS-B aircraft. Do not just trust the fusion posterior: independently
        # look for an ADS-B aircraft of a compatible class that passed within hearing range.
        from ..models import CATEGORY_TO_CLASS
        hear_km = {"jet": 15, "prop": 7, "helicopter": 8, "drone": 1}
        compatible = [a for a in aircraft if a["closest_km"] <= hear_km.get(CATEGORY_TO_CLASS.get(a["category"]) or cls, 10)
                      and (CATEGORY_TO_CLASS.get(a["category"]) in (None, cls) or cls in ("jet", "prop"))]
        h2_conf = max(min(0.8, best_post * 1.5), 0.3 if compatible else 0.0)
        h2 = "open" if (best_post >= 0.15 or compatible) else "ruled_out"
        reason = f"Fusion best-candidate posterior {best_post:.2f}."
        if compatible:
            a = compatible[0]
            reason += (f" But ADS-B history shows {a['icao24']} ({a['category']}) passing {a['closest_km']} km away at "
                       f"{a['alt_m']} m within the window: timing or class error could explain the mismatch.")
            openq.append(f"Could {a['icao24']} explain this event despite the timing mismatch (node clock error, atypical sound propagation)?")
        hyps.append({"label": "A known ADS-B aircraft, mis-timed or mis-classified", "status": h2,
                     "confidence": round(h2_conf, 2), "reasoning": reason,
                     "source_ids": ev_src + ([adsb["source_id"]] if adsb else [])})
        # H3: environmental noise
        ws = (wx.get("data") or {}).get("wind_speed_mps") or 0
        roads = [f for f in (osm.get("data") or {}).get("features", []) if f["kind"] in ("motorway", "trunk", "primary") and f["distance_m"] < 1500]
        bird_like = cls == "drone"  # birds are the classic acoustic confusion for small drones
        noise_open = ws >= 8 or bool(roads) or bird_like or mean_pa < 0.7
        noise_conf = round(min(0.6, (1 - mean_pa) + (0.15 if bird_like else 0) + (0.1 if roads else 0) + (0.1 if ws >= 8 else 0)), 2)
        hyps.append({"label": "Non-aircraft noise (wind, road, birds)", "status": "open" if noise_open else "ruled_out",
                     "confidence": noise_conf if noise_open else 0.1,
                     "reasoning": f"Mean acoustic aircraft probability {mean_pa:.2f}; wind {ws} m/s"
                     + (f"; major road {roads[0]['distance_m']} m away" if roads else "; no major road within 1.5 km")
                     + ("; drone-class sounds are often confused with birds" if bird_like else "") + ".",
                     "source_ids": ev_src + [s for s in [wx.get("source_id"), osm.get("source_id")] if s] or [src_fusion]})
        if wx:
            claims.append({"text": f"Weather: wind {ws} m/s from {(wx.get('data') or {}).get('wind_from_deg')} deg, "
                           f"temperature {(wx.get('data') or {}).get('temp_c')} C.", "source_ids": [wx["source_id"]], "confidence": 0.8})
        feats = (osm.get("data") or {}).get("features", [])
        for f in feats[:3]:
            claims.append({"text": f"{f['kind']} '{f['name']}' lies {f['distance_m']} m from the incident centroid.",
                           "source_ids": [osm["source_id"]], "confidence": 0.8})
        rc = [f for f in feats if f["kind"] in ("model_aircraft_field", "helipad", "aerodrome", "heliport")]
        if rc and cls in ("drone", "helicopter", "prop"):
            openq.append(f"Is activity at the nearby {rc[0]['kind']} ('{rc[0]['name']}', {rc[0]['distance_m']} m) consistent with this time?")
        # H4: sensor fault / spoofed node
        unhealthy = [h for h in health if h["data"]["matched_fraction"] < 0.2 and h["data"]["events_total"] > 5]
        hyps.append({"label": "Sensor fault or spoofed node", "status": "open" if unhealthy or not i["corroborated"] else "ruled_out",
                     "confidence": 0.3 if unhealthy else (0.15 if not i["corroborated"] else 0.05),
                     "reasoning": ("Node(s) with low matched fraction: " + ", ".join(h["data"]["node"]["node_id"] for h in unhealthy)) if unhealthy
                     else ("Corroborated by independent nodes." if i["corroborated"] else "Single-node detection; a fault cannot be excluded."),
                     "source_ids": [h["source_id"] for h in health] or [src_fusion]})
        if cov:
            claims.append({"text": "Neighbour coverage: " + "; ".join(f"{n['node_id']} had {n['n_events']} events" for n in cov["data"]["nodes"]) + ".",
                           "source_ids": [cov["source_id"]], "confidence": 0.9})
        if gn:
            d = gn["data"]
            claims.append({"text": f"Nearest ADS-B track {d['icao24']} plausibility {d['plausibility']} with {len(d['flags'])} GNSS flag(s).",
                           "source_ids": [gn["source_id"]], "confidence": 0.85})
            if d["plausibility"] < 0.8:
                openq.append(f"Track {d['icao24']} has implausible positions: could the real aircraft be elsewhere (spoofing), explaining the mismatch?")
        if not i["corroborated"]:
            openq.append("Only one node heard this. Would a second node or a camera keyframe in this direction confirm it?")
        openq.append("Analyst: does local knowledge (events, RC flying, emergency services) explain this?")
        top = max(hyps, key=lambda h: h["confidence"])
        return {
            "summary": f"{'Corroborated' if i['corroborated'] else 'Single-node'} unidentified {cls}-like acoustic event at "
                       f"{', '.join(i['node_ids'])}. Leading hypothesis: {top['label']} (confidence {top['confidence']:.2f}). Human review required.",
            "classification": top["label"], "confidence": top["confidence"],
            "timeline": sorted(timeline, key=lambda x: x["t"]), "claims": claims, "hypotheses": hyps,
            "open_questions": openq,
            "recommended_human_actions": ["Listen to the clip(s) if available", "Confirm or reject in the dashboard",
                                          "If confirmed, annotate with what it was so thresholds improve"],
        }


def make_brain(kind: str | None = None) -> Brain:
    kind = (kind or os.environ.get("SKYWATCH_BRAIN", "scripted")).lower()
    if kind == "gemini":
        return GeminiBrain()
    if kind in ("ollama", "qwen", "local"):
        return OllamaBrain()
    return ScriptedBrain()
