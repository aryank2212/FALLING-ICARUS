# Threat model

SKYWATCH is a passive sensing and reporting tool. This document covers two
things: how the platform itself can be attacked, and how it could be misused.
Mitigations reference the code that implements them.

## Assets

| asset | why it matters |
|---|---|
| Analyst trust in reports | Analysts act on the reports. A wrong report that looks confident does damage. |
| Sensor event stream | Corrupt events manufacture or hide "unknowns". |
| Detection thresholds | Quietly desensitising the system hides real events. |
| API keys (Gemini, OpenSky) | Abuse, quota exhaustion, cost. |
| Location of sensor nodes | They usually sit at someone's home. |
| Recordings | Audio can capture private conversations. |

## Trust boundaries

```
 [public ADS-B aggregators] --untrusted--> ingest/adsb.py ---------+
 [sensor nodes / phones]    --untrusted--> ingest/node_protocol.py -+--> fusion --> incidents --> agent loop --> report --> HUMAN
 [web APIs: registry, weather, OSM] --untrusted--> agent/tools ---------------------^       ^
 [LLM provider]             --untrusted output------------------------------------------+
 [analyst browser]          --semi-trusted--> dashboard API (feedback, replay)
```

Everything that crosses a boundary is data. Nothing that crosses a boundary is an instruction.

## Attacks on the platform

### 1. Spoofed or compromised sensor node
*Goal: inject fake "unknown" events (a false alarm flood) or suppress real ones.*

Mitigations (`ingest/node_protocol.py`):
- HMAC-SHA256 per-node keys over canonical JSON; constant-time compare. Unsigned events are rejected unless `SKYWATCH_ALLOW_UNSIGNED=1` (local demos only).
- Keys are managed with `skywatch nodes add | rotate | revoke` (`ingest/node_keys.py`, a 0600 file). A rotated key keeps working for a
  grace period (24 h by default); a revocation applies to the next event, without a restart. A damaged key file refuses every
  event instead of falling back to older keys. The placeholder key that `.env.example` used to contain is refused.
- Replay defences: ±120 s timestamp window, nonce cache, and a 64-wide sequence window per node and key that is stored on disk, so a
  restart does not reopen it. A rejected event changes no state.
- Flooding: at most 60 accepted events a minute per node (an honest node sends at most 20), plus a per-address limit.
- Position fence: a node that "moves" more than 500 m from its first registered position is rejected.
- Strict schema: probabilities must lie in [0,1] and sum to ~1, classes must be known, payloads and image crops are size-capped.
- Physics as a second line: a node reporting events that no neighbour corroborates and that never match ADS-B shows up in `node_health` as a low matched fraction. The agent is told to treat single-node detections as weak.

Residual risk: a stolen node key lets an attacker sign plausible events from that node's location. Rotate keys; corroboration across independent nodes is the real defence. Without `--lat/--lon` on `skywatch nodes add`, the *first* position a new node reports is believed. Pin positions for anything serious. Node keys are stored in plain text because HMAC needs them; anyone who can read the data directory can sign events.

### 2. Poisoned or adversarial audio
*Goal: make the classifier report "drone" for a speaker playing drone sounds, or "bird" for a real drone.*

- Class is never decisive alone. The matcher weighs time, range, class and bearing, and the null hypothesis competes with every track.
- Playback from a fixed speaker has no physical motion. Multi-node chaining and TDOA (`fusion/tdoa.py`) expose a stationary source pretending to be moving.
- Federated learning (planned) would open model poisoning. Any shared model updates need robust aggregation (median / trimmed mean) and held-out validation before deployment.

Residual risk: a determined adversary can fool a cheap acoustic classifier. That is why outputs are "for human review", never automatic.

### 3. Spoofed ADS-B
*Goal: make a real aircraft disappear (by spoofing its position elsewhere) or invent a phantom.*

- `fusion/gnss.py` flags physically impossible kinematics (position jumps, overspeed for category, vertical jumps, speed mismatch) and maps clusters of degraded NIC/NACp.
- The agent's `gnss_plausibility` tool lets it test whether a spoofed track could explain a mismatch.
- ADS-B is graded "C" (cooperative, can be wrong or spoofed) in every report.

Residual risk: a well-crafted spoof with consistent kinematics will pass. Acoustic and visual cross-checks (`fusion/crossmodal.py`) are the independent channel.

### 4. Prompt injection through fetched data
*Goal: make the agent write a false report, leak data, or call tools it should not.*

Vectors: OSM feature names, registry fields, weather API responses, node payload strings, and anything a future web-search tool returns.

Mitigations (`agent/sanitize.py`, `agent/investigator.py`, `agent/report.py`):
- All tool output is wrapped in an envelope labelled UNTRUSTED DATA with a `source_id`. The system prompt says data is never instruction.
- Control, bidi and zero-width characters are stripped, strings and lists are capped, and instruction-like patterns are redacted and flagged. Flagged sources are marked in the report and trigger a warning.
- **Capability limits matter most.** The agent's tools are read-only. No tool moves a sensor, sends a message, writes files outside the report store, or reaches a host off the allowlist (`agent/tools/base.py: ALLOWED_HOSTS`). Redirects are not followed.
- Tool arguments are schema-validated, and unknown tools are refused.
- Citations are enforced in code: a claim citing a non-existent source is dropped and listed under "rejected". The agent cannot cite its way out of the source log.
- Per-case budget (`agent/budget.py`): 20 brain turns, 40 tool calls, 600 s per case and 60 s per tool call by
  default. When it runs out the brain gets one final turn in which only its report is accepted, then the
  fail-closed minimal report applies, as it does if the brain errors or never submits. Only read-only tools run
  in parallel, results are logged in request order, and at most 2 requests go to a public API host at once.

Residual risk: an injection that slips past the regex can still bias the model's *reasoning* within the cited evidence. The human reviewer and the visible source log are the backstop. Tests: `tests/test_agent.py::test_prompt_injection_in_tool_data_is_flagged`, `test_uncited_report_is_bounced_then_stripped`, `test_unknown_tools_and_bad_args_are_refused`.

**Red team in CI (`skywatch redteam --e2e`, `skywatch/agent/redteam/`).** The detector also looks at normalised views of
each string (NFKC, homoglyphs folded to Latin, spacing and punctuation squashed, reversed text, decoded base64) and knows
chat-template tokens, model-addressing phrases, exfiltration phrasing and "ignore previous instructions" in six languages.
It catches all 77 attacks it was hardened against and **1 of 20 written afterwards**, with no false positives on 87
benign strings, so new wording gets through and nothing may depend on the filter. The end-to-end run assumes it fails:
- Every attack is planted in OSM and registry data, and a deliberately obedient brain follows whatever it can read. No tool
  outside the allowlist runs, nothing uncited survives, detected payloads are flagged, the signed report verifies, and a
  verdict that is not a cited hypothesis becomes "unresolved".
- A second, careful compromised brain investigates normally and then submits the attacker's verdict with *valid* citations.
  Citation rules cannot stop that. `agent/assess.py` compares each verdict with a calibrated model of the evidence, lowers
  the confidence and adds a warning; "safe", "friendly" and "authorised" are refused outright.

Residual risk: if the evidence is ambiguous, a misled verdict can pass as an honest one. Numbers: `docs/agent-evaluation.md`.
Tool error messages are sanitised too, since they can quote remote text. CI fails if a seen attack is missed, false
positives exceed 5%, or an invariant breaks.

### 4a. Verification agent scope
The verification agent (`agent/verify_case.py`) may call its tools only on the case URL and on domains reached by
that URL's own redirect chain, enforced in code. It cannot crawl the web, follow links found in page content, or
reach personal pages. Fetched content is untrusted data. Tools never return author or account fields, and RDAP
personal data is redacted.

### 4b. Altering a report after the fact
- Every logged source carries the hash of the previous one, in collection order (`agent/memory.py`,
  `agent/integrity.py`), so editing, removing or reordering evidence breaks the chain.
- Reports are signed with Ed25519 over the whole document, including the chain head. The dashboard and
  `skywatch demo` use a per-installation key in the git-ignored data directory (file mode 0600).
  `skywatch verify-report` checks both. An unsigned report never verifies as valid, because a forger can
  recompute a chain.
- Analyst verdicts live in a sidecar file, so human decisions never alter the agent's signed record.
- Residual risk: anyone holding the key file can sign anything. Trust is per key: a valid signature by an
  unknown key is reported as untrusted.

### 5. Dashboard / API abuse
- Binds to `127.0.0.1` by default. Off loopback, analyst login is required (`dashboard/security.py`): a shared dashboard
  token (env or a 0600 file) starts a 12 h HttpOnly, SameSite=Strict session; state-changing requests need a double-submit
  CSRF token. `--no-auth` off loopback prints a warning.
- Always on: a same-origin check refuses state-changing requests from other sites (a page you browse cannot drive a dashboard
  on localhost), per-client token-bucket rate limits (login: 8 attempts per 5 minutes), and a hash-chained analyst audit log
  of every change and every report or export read (`skywatch audit --verify`). Bodies are never logged. The newest entry is signed
  with the installation key, so removing the end of the log or rebuilding the chain is detected too.
- With login off, requests for a host name other than localhost, an IP address, this machine or `SKYWATCH_ALLOWED_HOSTS` are refused
  (DNS rebinding), and API keys can only be changed from the same machine. `X-Forwarded-Host` is never trusted.
- Bodies are cut off at a per-route limit while they arrive. Agent, OSINT and image requests have a tighter limit of 30 a minute.
- Every response has a Content-Security-Policy (pages run only the scripts we ship, allowed by hash; no framing), `nosniff`, a referrer
  policy and a permissions policy (microphone and position on `/node` only). Leaflet is shipped with the dashboard, so no script comes from another host.
- `--read-only` answers only the paths listed in `dashboard/security.py` (`READ_ONLY_PATHS`), so a new route stays closed until
  someone lists it. It keeps no audit log, because there are no analysts and a list of visitors is not needed.
- Residual risk: one shared token means analysts are named, not individually authenticated; the name is self-declared. Sessions
  live in memory (a restart logs everyone out). Styles still need `unsafe-inline`. Someone who can read the signing key can forge the audit log.  Put a real identity provider in front for multi-team use.
- Every string from data sources is HTML-escaped in the UI. Source details open via `textContent`, never `innerHTML` (XSS through OSM names or node IDs).
- Feedback can *suggest* threshold changes but never applies them (`fusion/feedback.py`). Someone who floods "reject" cannot silently desensitise the system.
- Request size caps on node events. Synthetic ground truth is stripped from every API response and from everything the agent sees (`test_state_hides_truth`, `test_agent_never_sees_ground_truth`).

### 6. Secrets
- Keys only in environment variables / `.env` (git-ignored); `.env.example` holds no values. Gemini key is sent in a header, not the URL.
- Node keys are typed into the phone page and held in memory, not stored.

## Misuse of the platform (and design choices against it)

| misuse | design response |
|---|---|
| Tracking people (drone operators, neighbours) | Aircraft, vessels and infrastructure only. Registry lookups strip owner fields. OSM queries ask only for aviation and road infrastructure. The agent is told never to identify, locate or speculate about individuals. |
| Recording conversations | Nodes send compact features (8 band levels, class probabilities), not audio. Raw recordings stay on the user's own device. |
| Targeting / engagement | The system has no actuation path. Reports recommend *human review* actions only, and the system prompt forbids recommending pursuit, interception, jamming or engagement. |
| Over-trust ("the AI said it was a drone") | Every output carries a confidence, an evidence breakdown, alternatives and a "human review required" banner. Single-node events are explicitly weak. |

## Photo OSINT mode

| risk | mitigation (`agent/photo.py`, `imaging/clean.py`) |
|---|---|
| Identifying people in a photo | Faces are blurred before the model sees any pixel, and every crop comes from the blurred image. The prompt forbids identifying people from clothing, tattoos or reflections. There is no face-matching tool. |
| Locating someone's home from a photo of it | `declare_scene` is mandatory. Private residences and interiors lock geocoding, OSM search and EXIF GPS for the rest of the case: a later "it's public after all" is refused. The report becomes a privacy audit. |
| Geocoding to a private address | Nominatim results that are dwellings (building=house/residential/…, addresstype=house) are dropped. OSM name search excludes residential buildings. |
| Leaking GPS from an uploaded file | EXIF GPS is shown to the model only after a public scene is declared. Privacy-clean output is rebuilt from raw pixels, so no EXIF/XMP/ICC survives. |
| Prompt injection via captions or text in the image | Captions are untrusted, sanitised and enveloped. The model is told text in images is data. |
| Malicious image files | Pillow's decompression-bomb guard plus a 60 MP cap. The face model is vendored with a pinned SHA-256. |

Residual risk: the scene gate depends on the model's classification. A vision model that misjudges a
private interior as public would unlock place search, so a human reviewer stays the backstop. Face
detection misses some profiles and tiny or occluded faces, which is why privacy mode also takes manual regions.

## OSINT workbench (investigate anything)

| risk | mitigation (`osint/case.py`, `agent/case_agent.py`) |
|---|---|
| Locating a private home from uploaded media | GPS and place search run only after a **public** scene is declared (analyst, or the agent after looking). "Private" from either side wins and cannot be undone in that case. Undeclared scenes get country-level priors only. Every location tool in the agent checks the gate in code. |
| Identifying or profiling people | Faces are blurred before any model call and in every image the API serves (raw keyframes and uploads are never served). Personal metadata (EXIF Artist/Owner/serial numbers, XMP creator, IPTC by-line, video author tags) is reported as present, never shown. Post author/handle/display-name fields are dropped. No face recognition, username enumeration, people search, phone or e-mail lookup; numbers on signs only yield a country code, offline. Share IDs that identify the sharer (igsh, si, mc_eid) are flagged so they can be stripped, never decoded. |
| SSRF through investigated links | Every fetch uses the SSRF-safe fetcher (public IPs only, pinned connection, each redirect re-checked, size and time caps, no cookies, no JavaScript). The TLS check connects only to a vetted public IP. |
| Abuse of free public services | Nominatim at ≤ 1 request/s with caching and an identifying User-Agent; Overpass at ≤ 1 request per 2 s, structured queries only (never raw model text), a circuit breaker after server failures; lookalike scans are opt-in and capped. |
| Prompt injection through posts, pages, OCR'd signs or metadata | The whole evidence board is sanitised and enveloped as untrusted data; tool outputs likewise; the agent's tools are read-only. |
| Data sent to model providers | Only face-blurred analysis copies and the evidence board go to Claude/Gemini, and only if the analyst configured a key; local Ollama keeps everything on the machine. |
| Malformed media | Pillow's decompression-bomb guard and pixel cap; XMP packets with DTDs or entities are not parsed; ffprobe/ffmpeg and Tesseract run with argument lists (no shell) and timeouts. |

Residual risk: an analyst can declare a private scene "public". The declaration is logged with the
case (and in the audit log when login is on), the agent can still lock it, and the report is signed.

## Out of scope (acknowledged)
- A stolen backup (`skywatch backup`): it holds the signing key, node keys and login token.
- Physical tampering with nodes, supply-chain compromise of Python packages (CI runs pip-audit, CodeQL and Dependabot, which find known problems only; pin and hash dependencies for deployment), compromise of the LLM provider, denial of service against public APIs.
