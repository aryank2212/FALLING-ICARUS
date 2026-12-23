"""Settings: API keys and model choices from the dashboard instead of hand-editing .env (#57).

* ``GET  /api/settings/keys``  -> each setting's label, whether it is set, and a masked hint
  (secrets show only the last 4 characters; they are never returned in full).
* ``POST /api/settings/keys``  -> {name: value, ...}; an empty value removes a setting. Only the
  allow-listed names below can be set (so this can never write PATH or an arbitrary env var).
  Values take effect immediately (``os.environ``) and persist to ``.env`` (chmod 0600), which the
  CLI loads on the next start. The new brain availability is returned.

Secrets are write-only: once saved, the dashboard shows that a key is set but never shows it again.
The endpoint is same-origin only and, off loopback, behind the analyst login and CSRF like every
other mutating route. Nothing here is logged with its value.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from ..security import write_private
from . import RouteContext

# name -> (secret?, label). Only these can be set.
SETTABLE: dict[str, tuple[bool, str]] = {
    "SKYWATCH_BRAIN": (False, "Default agent brain: scripted | gemini | claude | ollama | auto"),
    "ANTHROPIC_API_KEY": (True, "Claude API key (console.anthropic.com)"),
    "ANTHROPIC_MODEL": (False, "Claude model id (default claude-opus-5-5; sonnet is cheaper)"),
    "GEMINI_API_KEY": (True, "Gemini API key — free tier (aistudio.google.com)"),
    "GEMINI_MODEL": (False, "Gemini model id(s), comma-separated fallback chain"),
    "OLLAMA_HOST": (False, "Local Ollama host URL (default http://localhost:11434)"),
    "OLLAMA_MODEL": (False, "Ollama model (blank = pick the best installed)"),
    "OLLAMA_VISION_MODEL": (False, "Ollama vision helper for a text-only model"),
    "OPENSKY_CLIENT_ID": (False, "OpenSky OAuth client id (live flights)"),
    "OPENSKY_CLIENT_SECRET": (True, "OpenSky OAuth client secret"),
    "WORLDNEWSAPI_KEY": (True, "World News API key (optional news layer)"),
    "SKYWATCH_OVERPASS_URL": (False, "Your own Overpass API URL (optional, avoids public rate limits)"),
    "ADSB_PROVIDER": (False, "ADS-B provider: adsb.lol | airplanes.live | opensky"),
}
_VALUE = re.compile(r"^[^\r\n\x00]{0,500}$")   # one line, no control characters, <= 500 chars


def _mask(name: str, secret: bool) -> dict[str, Any]:
    v = os.environ.get(name, "")
    label = SETTABLE[name][1]
    if not v:
        return {"name": name, "secret": secret, "set": False, "label": label}
    hint = ("…" + v[-4:]) if secret and len(v) > 4 else ("set" if secret else v[:120])
    return {"name": name, "secret": secret, "set": True, "hint": hint, "label": label}


def _persist(path: Path, updates: dict[str, str | None]) -> None:
    lines = path.read_text().splitlines() if path.exists() else []
    seen: set[str] = set()
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s and (k := s.split("=", 1)[0].strip()) in updates:
            seen.add(k)
            if updates[k] is not None:
                out.append(f"{k}={updates[k]}")
            continue
        out.append(ln)
    for k, v in updates.items():
        if k not in seen and v is not None:
            out.append(f"{k}={v}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_private(path, "\n".join(out) + "\n")


def register(app: Any, ctx: RouteContext) -> None:
    env_path = Path(os.environ.get("SKYWATCH_ENV_FILE", ".env"))

    @app.get("/api/settings/keys")
    def get_keys() -> dict[str, Any]:
        from ...agent.brain import brain_status
        return {"settings": [_mask(n, s) for n, (s, _) in SETTABLE.items()], "brains": brain_status(),
                "env_file": str(env_path), "note": "Secrets are write-only: saved keys are shown as set, never in full."}

    @app.post("/api/settings/keys")
    async def set_keys(req: Request) -> dict[str, Any]:
        raw = await req.body()
        if len(raw) > 20_000:
            raise HTTPException(413, "too large")
        import json
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise HTTPException(400, "invalid JSON") from None
        if not isinstance(body, dict) or not body:
            raise HTTPException(400, "expected a non-empty object of {name: value}")
        updates: dict[str, str | None] = {}
        for name, value in body.items():
            if name not in SETTABLE:
                raise HTTPException(400, f"'{name}' is not a settable option")
            if value is None or (isinstance(value, str) and value.strip() == ""):
                updates[name] = None                       # remove
                continue
            if not isinstance(value, str) or not _VALUE.match(value):
                raise HTTPException(400, f"'{name}' must be a single-line string of at most 500 characters")
            updates[name] = value.strip()
        req.state.audit_detail = "changed " + ", ".join(sorted(updates))   # names only, never values
        # apply live, then persist
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        try:
            _persist(env_path, updates)
            persisted = True
        except OSError as e:
            persisted = False
            err = f"applied for this run, but could not write {env_path}: {type(e).__name__}"
        from ...agent.brain import brain_status
        out: dict[str, Any] = {"updated": sorted(updates), "settings": [_mask(n, s) for n, (s, _) in SETTABLE.items()],
                               "brains": brain_status(), "persisted": persisted}
        if not persisted:
            out["warning"] = err
        return out
