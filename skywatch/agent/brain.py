"""Brain interface: the swappable reasoning model behind the investigator.

* GeminiBrain:   Gemini API (free tier), native function calling.
* ClaudeBrain:   Anthropic Messages API, native tool use and vision.
* OllamaBrain:   local model via Ollama; picks the best installed model, falls back to a JSON-in-text
                 tool protocol for models without tool calling, and pairs text-only models with a
                 local vision helper (``ollama_describe``).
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
        if r.status_code in (429, 500, 502, 503, 504, 529) and attempt < retries:  # 529: Anthropic overloaded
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


DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"


class ClaudeBrain(Brain):
    """Anthropic Messages API with native tool use and vision (images in user turns and in tool results).

    ANTHROPIC_API_KEY (required) and ANTHROPIC_MODEL (default claude-opus-5-5; claude-sonnet-5-5 is
    cheaper). Assistant turns are replayed verbatim from the raw response so tool_use ids line up.
    """
    name = "claude"

    def __init__(self, model: str | None = None, api_key: str | None = None, max_tokens: int = 8192):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set (put it in .env, never in code)")
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_CLAUDE_MODEL
        self.max_tokens = max_tokens
        self.base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        self.client = httpx.Client(timeout=300.0)
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.name = "claude:unanswered"

    @staticmethod
    def _img(im: dict[str, str]) -> dict[str, Any]:
        return {"type": "image", "source": {"type": "base64", "media_type": im.get("mime", "image/jpeg"), "data": im["b64"]}}

    def _messages(self, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []

        def add_user(blocks: list[dict[str, Any]]) -> None:
            if out and out[-1]["role"] == "user":
                out[-1]["content"].extend(blocks)   # consecutive user content goes in one turn
            else:
                out.append({"role": "user", "content": blocks})

        def flush() -> None:
            if results:
                add_user(list(results))
                results.clear()

        for m in history:
            if m["role"] == "tool":
                content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(m["content"], default=str)[:100_000]}]
                for im in m.get("images", []):
                    content += [{"type": "text", "text": f"[image {im.get('label', '')}]"}, self._img(im)]
                results.append({"type": "tool_result", "tool_use_id": m["call_id"], "content": content})
                continue
            flush()
            if m["role"] == "user":
                blocks: list[dict[str, Any]] = [{"type": "text", "text": m["text"]}]
                for im in m.get("images", []):
                    blocks += [{"type": "text", "text": f"[image {im.get('label', '')}]"}, self._img(im)]
                add_user(blocks)
            elif m["role"] == "assistant":
                raw = m.get("raw")
                if isinstance(raw, dict) and raw.get("provider") == "anthropic" and raw.get("content"):
                    content = raw["content"]
                else:
                    content = ([{"type": "text", "text": m["text"]}] if m.get("text") else []) + \
                              [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in m.get("tool_calls", [])]
                out.append({"role": "assistant", "content": content or [{"type": "text", "text": "(no text)"}]})
        flush()
        return out

    def next(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BrainTurn:
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": system, "messages": self._messages(history),
                "tools": [{"name": t["name"], "description": t.get("description", "")[:1024],
                           "input_schema": t.get("parameters") or {"type": "object", "properties": {}}} for t in tools]}
        r = _post_with_retry(self.client, f"{self.base}/v1/messages", json=body,
                             headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        j = r.json()
        for k in self.usage:
            self.usage[k] += int((j.get("usage") or {}).get(k, 0) or 0)
        blocks = j.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text") or None
        calls = [ToolCall(b["id"], b["name"], b.get("input") or {}) for b in blocks if b.get("type") == "tool_use"]
        self.name = f"claude:{j.get('model', self.model)}"
        return BrainTurn(text, calls, raw={"provider": "anthropic", "content": blocks, "stop_reason": j.get("stop_reason")})


# preference when choosing an installed Ollama model automatically (vision + tool calling first)
OLLAMA_PREFERENCE = ("qwen3-vl", "qwen2.5vl", "qwen2.5-vl", "gemma3", "llama4", "mistral-small3", "llama3.2-vision", "minicpm-v",
                     "llava", "moondream", "qwen3", "qwen2.5", "llama3")


def ollama_models(host: str | None = None, timeout: float = 3.0) -> list[dict[str, Any]]:
    host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
    r = httpx.get(f"{host}/api/tags", timeout=timeout)
    r.raise_for_status()
    out = []
    for m in r.json().get("models", []):
        caps = set(m.get("capabilities") or [])
        if not caps:  # older servers: ask per model
            try:
                caps = set(httpx.post(f"{host}/api/show", json={"model": m["name"]}, timeout=timeout).json().get("capabilities") or [])
            except (httpx.HTTPError, ValueError):
                caps = set()
        if "embedding" in caps and "completion" not in caps:
            continue
        out.append({"name": m["name"], "vision": "vision" in caps, "tools": "tools" in caps, "caps": caps,
                    "params": (m.get("details") or {}).get("parameter_size"), "size_gb": round(m.get("size", 0) / 1e9, 1)})
    return out


def pick_ollama_model(models: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The model that drives the investigation: tool calling matters more than vision (a separate
    vision helper can describe images); tiny models last."""
    def rank(m: dict[str, Any]) -> tuple[int, int]:
        fam = next((i for i, p in enumerate(OLLAMA_PREFERENCE) if m["name"].startswith(p)), len(OLLAMA_PREFERENCE))
        tiny = m["name"].startswith("moondream")
        return (0 if m["vision"] and m["tools"] else 1 if m["tools"] else 2 if m["vision"] and not tiny else 3, fam)
    return min(models, key=rank) if models else None


VISION_PREFERENCE = ("qwen3-vl", "qwen2.5vl", "qwen2.5-vl", "gemma3", "llama3.2-vision", "minicpm-v", "llava", "moondream")


def pick_vision_helper(models: list[dict[str, Any]]) -> dict[str, Any] | None:
    vis = [m for m in models if m["vision"]]
    return min(vis, key=lambda m: next((i for i, p in enumerate(VISION_PREFERENCE) if m["name"].startswith(p)), 99)) if vis else None


def ollama_describe(image_b64: str, question: str, model: str | None = None, host: str | None = None, timeout: float = 180.0) -> str:
    """Ask a local vision model one question about one image (used when the main brain cannot see)."""
    host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
    if not model:
        h = pick_vision_helper(ollama_models(host))
        if not h:
            raise RuntimeError("no local vision model installed (e.g. ollama pull qwen2.5vl:7b)")
        model = h["name"]
    r = httpx.post(f"{host}/api/generate", json={"model": model, "prompt": question[:1000], "images": [image_b64], "stream": False,
                                                  "options": {"temperature": 0.1, "num_predict": 300}}, timeout=timeout)
    r.raise_for_status()
    return f"[{model}] " + (r.json().get("response") or "").strip()[:1500]


TEXT_TOOL_PROTOCOL = """
TOOLS. You call tools by replying with ONLY one JSON object and nothing else:
{"tool": "<tool name>", "arguments": { ... }}
Call one tool per reply. You will get the result back, then continue. Available tools:
"""


def _first_json_object(text: str) -> dict[str, Any] | None:
    """The first balanced {...} in a reply that parses as JSON (models wrap calls in prose or code fences)."""
    for start in [i for i, ch in enumerate(text) if ch == "{"][:20]:
        depth, in_str, esc = 0, False, False
        for j in range(start, len(text)):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:j + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
    return None


def parse_text_tool_call(text: str, tool_names: set[str]) -> ToolCall | None:
    obj = _first_json_object(text or "")
    if not obj:
        return None
    name = obj.get("tool") or obj.get("name") or (obj.get("function") or {}).get("name")
    args = obj.get("arguments", obj.get("args", obj.get("parameters", (obj.get("function") or {}).get("arguments", {}))))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            args = {}
    if name not in tool_names or not isinstance(args, dict):
        return None
    return ToolCall(uuid.uuid4().hex[:8], name, args)


class OllamaBrain(Brain):
    """Local model via Ollama. Picks the best installed model when OLLAMA_MODEL is unset (vision and
    tool calling first). Models without native tool calling (many vision models) use a JSON-in-text
    protocol instead, so they can still drive the investigation. The context window is raised from
    Ollama's small default (OLLAMA_NUM_CTX, default 16384): a truncated history is the most common
    reason local agents lose track and never submit a report. A text-only model gets a local vision
    helper (OLLAMA_VISION_MODEL, or the best installed vision model) through the describe_image tool."""
    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None):
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.client = httpx.Client(timeout=600.0)
        self.native_tools = True
        self.vision = True
        wanted = model or os.environ.get("OLLAMA_MODEL")
        try:
            models = ollama_models(self.host)
        except (httpx.HTTPError, ValueError) as e:
            raise RuntimeError(f"Ollama is not reachable at {self.host}: {type(e).__name__}") from None
        info = next((m for m in models if m["name"] == wanted or m["name"].split(":")[0] == wanted), None) if wanted else pick_ollama_model(models)
        if wanted and info is None:
            raise RuntimeError(f"Ollama model '{wanted}' is not installed (ollama pull {wanted})")
        if info is None:
            raise RuntimeError("no chat model installed in Ollama (e.g. ollama pull qwen2.5vl:7b)")
        self.model = info["name"]
        self.native_tools, self.vision = bool(info["tools"]), bool(info["vision"])
        self.num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "12288"))
        self.thinking: bool | None = (os.environ.get("OLLAMA_THINK", "0") == "1") if "thinking" in info.get("caps", set()) else None
        helper = pick_vision_helper(models) if not self.vision else None
        self.vision_helper = (os.environ.get("OLLAMA_VISION_MODEL") or (helper["name"] if helper else None)) if not self.vision else None
        self.name = "ollama:unanswered"

    def _msgs(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.native_tools:
            system = system + TEXT_TOOL_PROTOCOL + "\n".join(
                f"- {t['name']}: {t.get('description', '')[:300]} ARGUMENTS SCHEMA: {json.dumps(t.get('parameters', {}), separators=(',', ':'))[:1500]}"
                for t in tools)
        msgs: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for m in history:
            if m["role"] == "user":
                um: dict[str, Any] = {"role": "user", "content": m["text"]}
                if m.get("images") and self.vision:
                    um["images"] = [im["b64"] for im in m["images"]]
                msgs.append(um)
            elif m["role"] == "assistant":
                if self.native_tools:
                    msgs.append({"role": "assistant", "content": m.get("text") or "",
                                 "tool_calls": [{"function": {"name": c.name, "arguments": c.args}} for c in m.get("tool_calls", [])]})
                else:
                    calls = m.get("tool_calls", [])
                    msgs.append({"role": "assistant", "content": json.dumps({"tool": calls[0].name, "arguments": calls[0].args})
                                 if calls else (m.get("text") or "")})
            elif m["role"] == "tool":
                if self.native_tools:
                    msgs.append({"role": "tool", "content": json.dumps(m["content"], default=str)[:40_000], "tool_name": m["name"]})
                else:
                    msgs.append({"role": "user", "content": f"RESULT of {m['name']}: " + json.dumps(m["content"], default=str)[:40_000]})
                if m.get("images") and self.vision:
                    msgs.append({"role": "user", "content": "Images returned by " + m["name"] + ": "
                                 + ", ".join(im["label"] for im in m["images"]), "images": [im["b64"] for im in m["images"]]})
        return msgs

    def next(self, system: str, history: list[dict[str, Any]], tools: list[dict[str, Any]]) -> BrainTurn:
        body: dict[str, Any] = {"model": self.model, "messages": self._msgs(system, history, tools), "stream": False,
                                "options": {"temperature": 0.2, "num_ctx": self.num_ctx}}
        if self.thinking is not None:
            body["think"] = self.thinking   # long hidden reasoning makes every step slow; off unless OLLAMA_THINK=1
        if self.native_tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        r = self.client.post(f"{self.host}/api/chat", json=body)
        if r.status_code == 400 and self.native_tools and "does not support tools" in r.text:
            self.native_tools = False      # switch protocols and retry once
            return self.next(system, history, tools)
        r.raise_for_status()
        msg = r.json().get("message", {})
        self.name = f"ollama:{self.model}" + ("" if self.native_tools else " (text tools)")
        if not self.native_tools:
            content = msg.get("content") or ""
            call = parse_text_tool_call(content, {t["name"] for t in tools})
            return BrainTurn(None if call else content or None, [call] if call else [])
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
        if not calls and msg.get("content"):   # some models still answer in text even with native tools
            call = parse_text_tool_call(msg["content"], {t["name"] for t in tools})
            if call:
                calls = [call]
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
    if kind == "auto":
        kind = brain_status()["recommended"]
    if kind == "gemini":
        return GeminiBrain()
    if kind in ("claude", "anthropic"):
        return ClaudeBrain()
    if kind in ("ollama", "qwen", "local"):
        return OllamaBrain()
    return ScriptedBrain()


def brain_status() -> dict[str, Any]:
    """Which brains can run here, and what each would need. Never returns key values."""
    out: list[dict[str, Any]] = []
    ck = bool(os.environ.get("ANTHROPIC_API_KEY"))
    out.append({"kind": "claude", "available": ck, "vision": True, "model": os.environ.get("ANTHROPIC_MODEL") or DEFAULT_CLAUDE_MODEL,
                "needs": None if ck else "set ANTHROPIC_API_KEY in .env (paid; console.anthropic.com)"})
    gk = bool(os.environ.get("GEMINI_API_KEY"))
    out.append({"kind": "gemini", "available": gk, "vision": True, "model": os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODELS.split(",")[0],
                "needs": None if gk else "set GEMINI_API_KEY in .env (free tier: aistudio.google.com)"})
    try:
        models = ollama_models(timeout=1.5)
        pick = None
        want = os.environ.get("OLLAMA_MODEL")
        if want:
            pick = next((m for m in models if m["name"] == want or m["name"].split(":")[0] == want), None)
        pick = pick or pick_ollama_model(models)
        helper = pick_vision_helper(models) if pick and not pick["vision"] else None
        weak = bool(pick and pick["name"].startswith("moondream")) or bool(helper and helper["name"].startswith("moondream"))
        out.append({"kind": "ollama", "available": bool(pick and (pick["tools"] or pick["vision"])),
                    "vision": bool(pick and (pick["vision"] or helper)), "tools": bool(pick and pick["tools"]),
                    "model": pick["name"] if pick else None, "vision_helper": helper["name"] if helper else None,
                    "installed": [m["name"] for m in models],
                    "needs": None if pick and pick["vision"] and pick["tools"] else
                    "a stronger local vision model, e.g. ollama pull qwen2.5vl:7b (~6 GB)",
                    "quality": "image understanding is weak (tiny vision model)" if weak else None})
    except (httpx.HTTPError, ValueError, OSError):
        out.append({"kind": "ollama", "available": False, "vision": False, "model": None,
                    "needs": "install and start Ollama, then ollama pull qwen2.5vl:7b"})
    out.append({"kind": "scripted", "available": True, "vision": False, "model": "rules",
                "needs": None, "note": "cannot see images: reports the deterministic evidence only"})
    rec = next((b["kind"] for b in out if b["available"] and b["vision"] and b["kind"] != "ollama"), None) or \
        next((b["kind"] for b in out if b["kind"] == "ollama" and b["available"] and b.get("tools")), None) or "scripted"
    return {"brains": out, "recommended": rec, "default": os.environ.get("SKYWATCH_BRAIN", "scripted")}
