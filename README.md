# SKYWATCH · project FALLING-ICARUS

**Unidentified event triage for the sky, from free data and cheap sensors.**

SKYWATCH fuses public ADS-B data with acoustic sensor nodes (a phone, an ESP32
with a mic, or a recording) to work out *which aircraft you just heard*. Anything
aircraft-like that no transponder explains is flagged as an **unidentified event**.
An AI agent then investigates it and writes a sourced, confidence-scored report for
a human to confirm or reject.

> Passive and observational only. It detects, identifies, tracks and reports. It never
> directs, pursues, jams or engages anything. Aircraft and infrastructure only, never
> people. A human reviews every conclusion.

```bash
uv venv && uv pip install -e ".[dev]"       # or: python -m venv .venv && pip install -e ".[dev]"
skywatch demo                                # no hardware, no API keys
# open http://127.0.0.1:8000
```

The demo generates a synthetic hour over three nodes (≈45 ADS-B aircraft, hidden drones,
a transponder-off helicopter, birds, wind, road noise, a spoofed track), runs fusion,
investigates the top incidents with the offline agent, and serves the dashboard.

To show it to people without hardware, run `skywatch demo --read-only`. It plays the session on a loop with every
incident already investigated, and refuses every change, upload and lookup. Add `--session DIR` to replay your own
recording. On a network address a synthetic demo needs no login; a real recording keeps the login, because it shows
where the nodes are (`--no-auth` opens it). To use a public name, set `SKYWATCH_ALLOWED_HOSTS`.

![dashboard](docs/media/dashboard.png)

Demo walkthrough (40 s): [`docs/media/demo.mp4`](docs/media/demo.mp4)

## Results (held-out synthetic benchmark)

| | |
|---|---|
| Track matching precision / recall | **0.82 / 0.82** |
| Unidentified-event flag precision / recall | **0.56 / 0.65** |
| Hidden objects (drones, dark helicopters) surfaced | **55 / 70** |
| Noise (bird / wind / road) false-alarm rate | **9.2 %** |
| Aircraft class accuracy: acoustics alone → after ADS-B fusion | **0.75 → 0.87** |
| Track-matching F1 with vs. without sound-delay correction | **0.82 vs 0.67** |
| Spoofed ADS-B tracks caught by GNSS monitor | **10 / 10** |
| Fusion latency per event · event→report (offline agent) | **~11 ms · ~4 ms** |

Thresholds are tuned on dev seeds and reported on 10 separate held-out seeds. **These are
synthetic numbers.** The generator deliberately disagrees with the matcher's assumptions,
but it is still a model. Read [docs/evaluation.md](docs/evaluation.md) for the full
protocol, per-class tables and ablations, and [docs/limitations.md](docs/limitations.md)
before trusting any of it. Reproduce with `skywatch eval`. The same scenarios rendered to
sound and run through the real event extractor are in [docs/audio-evaluation.md](docs/audio-evaluation.md).

## How it works

```mermaid
flowchart LR
  ADSB[ADS-B<br/>adsb.lol · airplanes.live · OpenSky] --> F
  NODE[Phone / ESP32 / WAV<br/>signed events] --> CLS[Audio class<br/>PANNs or heuristic] --> F
  F[Fusion<br/>sound-delay back-correction<br/>probabilistic match vs. null] --> M[matched]
  F --> N[noise]
  F --> U[unidentified] --> TRI[Triage<br/>multi-node corroboration] --> AG
  AG[Agent<br/>Gemini · local Qwen · scripted] <--> TOOLS[read-only tools<br/>ADS-B history · registry · weather<br/>OSM · GNSS plausibility · node health]
  AG --> REP[Report<br/>every claim cited] --> HUMAN[Analyst<br/>confirm · reject · annotate]
  ADSB --> GNSS[GNSS spoofing /<br/>jamming monitor] --> HUMAN
```

1. **Sound-delay back-correction.** You hear a jet at 10 km about 29 s late, by which time it has
   moved about 7 km. SKYWATCH solves `t_emit + R(t_emit)/c = t_obs` against each ADS-B track, predicts
   when its loudness peak should arrive, and compares bearings with where the aircraft *was*.
2. **Probabilistic matching.** Timing, audibility at range, acoustic class vs. ADS-B emitter
   category, and bearing each contribute a log-likelihood. A "no ADS-B source" hypothesis
   competes with every track. Every decision carries its full evidence breakdown.
3. **Chaining and self-calibration.** A match at node A predicts arrival at node B. Confident
   matches estimate each node's clock offset, applied only when statistically significant.
4. **Unidentified event triage.** Unexplained aircraft-like events become incidents. Detections at
   different nodes that one physically plausible source could explain corroborate each other.
5. **Investigation agent.** Plan, collect, analyse, seek disconfirming evidence, grade sources, report.
   The loop enforces the rules in code: tool allowlist, schema-validated arguments, untrusted-data
   envelopes, and a claim graph that drops any claim without a logged source. The agent has to rule
   out or leave open at least one alternative.
6. **Human in the loop.** The dashboard shows the map, tracks, events (with lines to the
   back-corrected emission point), the incident queue, reports with clickable sources, and
   replay with different parameters. Confirm, reject and annotate are logged and feed threshold
   *suggestions*, never automatic changes.

More: [docs/architecture.md](docs/architecture.md).

## Docker

```bash
docker compose up                                  # synthetic demo on http://localhost:8000
docker compose exec skywatch cat /data/keys/dashboard_token   # analyst login token
SKYWATCH_LAT=52.05 SKYWATCH_LON=5.15 docker compose up skywatch-live    # your own station, on port 8001
```

The image runs as a non-root user on a read-only filesystem with all capabilities dropped; data lives
in a named volume. The port is published on 127.0.0.1 only. [docs/deployment.md](docs/deployment.md) covers the
config file, HTTPS for phones, alerts, monitoring, backups and upgrades.

## Using real data

```bash
cp .env.example .env                     # optional keys; never commit .env

# 1. Live dashboard: ADS-B around you + your phone as a sensor node
skywatch serve --live --lat 52.05 --lon 5.15 --host 0.0.0.0 --ssl-cert cert.pem --ssl-key key.pem
#    open https://<laptop-ip>:8000/node on your phone (mic access needs HTTPS)
#    and enter the key printed by: skywatch nodes add phone-1 --lat 52.05 --lon 5.15
#    (later: skywatch nodes rotate phone-1, skywatch nodes revoke phone-1; no restart needed)

# 2. Record ground truth and evaluate on your own passes
skywatch record-adsb --lat 52.05 --lon 5.15 --minutes 60 --out data/runtime/s1/adsb.jsonl
skywatch extract-audio rec.wav --node phone-1 --t0 1765000000 --out data/runtime/s1/events.jsonl
#    add stations.json, label events with a "truth" field, then:
skywatch eval-real --session data/runtime/s1

# 3. Swap the brain
SKYWATCH_BRAIN=gemini GEMINI_API_KEY=... skywatch investigate --online   # model chain: GEMINI_MODEL
SKYWATCH_BRAIN=ollama OLLAMA_MODEL=qwen2.5:7b skywatch investigate
skywatch investigate --record case.json && skywatch replay-case case.json --check   # re-run a case offline
skywatch agent-bench --gate --jobs 4                                       # docs/agent-evaluation.md
```

Self-signed cert for the phone node: `openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem -days 30 -subj /CN=skywatch`.

Optional heavy backends: `pip install -e ".[audio]"` (PANNs) and `".[vision]"` (RF-DETR, Grounding DINO).

## Photo OSINT: find where an open-source image was taken

```bash
skywatch photo street.jpg --text "caption or post text"      # vision brain (Gemini) geolocates it
skywatch clean street.jpg --region 0.6,0.1,0.9,0.3            # shareable copy: metadata stripped, faces + region blurred
skywatch clean sign.jpg --enhance text                        # make faint text readable
```

The agent gets an **image selection tool** (crop and zoom into signs, text and landmarks, optionally
enhanced) and an **image cleaner** (text / low-light / denoise enhancement for reading, or privacy
mode, which writes a copy with all metadata removed and faces plus chosen regions blurred). It also
gets OSM geocoding, named-feature search around a candidate, sun position and historical weather.
It works through the same cited, graded, human-reviewed report contract as incidents, and adds a
location estimate with an honest radius.

In the dashboard's **Photo** tab you can upload an image, add a caption, and switch four settings
(saved in the browser, recorded in every report):

| toggle | on (default) | off |
|---|---|---|
| Face blur | faces blurred in the shareable copy | shareable copy keeps faces |
| GPS hide | GPS removed from the shareable copy | GPS kept in the copy (e.g. your own photo) |
| Addresses hidden | places reported at ~1 km, no street addresses | full precision for the public place found |
| Captions | caption sent to the agent as clues | pixels only |

Privacy guardrails that no toggle can turn off, enforced in code:
- Faces are detected (YuNet) and blurred before any pixel reaches the model, and crops are cut from the
  blurred image.
- The agent must classify the scene first. A private home or interior permanently locks the location
  tools and EXIF GPS, and the report becomes a privacy audit of what the image exposes.
- Geocoding never resolves to an individual dwelling.

## Investigate anything: the OSINT workbench

One input for everything: paste links to posts or pages, domains, IP addresses, captions or claims,
and drop in photos or videos. The dashboard's **Investigate** tab (or `skywatch osint`) works out
what each input is, runs every collector that applies in parallel, and fuses the results into one
signed evidence board with location candidates on the map. One **▶ RUN** button gathers everything
and then runs the AI agent over it; a **⚙ API keys & models** panel lets you set your Claude/Gemini/
OpenSky keys and model choices from the browser (written to `.env`, chmod 0600, secrets write-only)
instead of editing files by hand.

| input | what runs |
|---|---|
| photo | full EXIF/XMP/IPTC (time with UTC offset, GPS with heading and accuracy, newsroom place fields, edit history), file-name timestamps, embedded-thumbnail mismatch, C2PA/AI declarations, ELA/noise hints, scene-text OCR in 23 languages, reverse-image-search hand-offs |
| video | container metadata (creation time, the phone's location tag, device, encoder), scene-change keyframes, each through the photo pipeline |
| post / page link | post time decoded from the ID (X, TikTok, Instagram, Threads, Bluesky, Mastodon, Discord, LinkedIn), public metadata without login (X, YouTube, TikTok, Bluesky, Mastodon, Reddit, Telegram), page metadata, Wayback first-seen, the post's images, hidden redirects and tracking/sharer IDs in the URL |
| domain / host | RDAP registration, DNS, certificate transparency, TLS certificate, hosting network, open ports and CVEs (Shodan InternetDB), tech stack, analytics/ad IDs, favicon hash, mail spoofability, urlscan and OTX history, lookalike domains |
| IP | reverse DNS, network owner, open ports, links to Shodan/Censys/AbuseIPDB |
| text | phone prefixes, country-code domains, coordinates and plus codes, postcodes, currency, street words, distinctive letters, language |

**Location fusion.** Candidates come from GPS, coordinates in text, IPTC place fields, names read
on signs searched in OpenStreetMap, *pairs* of names found next to each other (a shop and a street),
postcodes, and country priors (phone codes, domains, language, currency, the camera's UTC offset).
Independent clues landing in the same town reinforce each other; captions are treated as claims to
test, not evidence. An optional shadow measurement adds the sun-elevation band. Every candidate
carries its evidence and Street View / satellite / Mapillary links. On a real Commons photo of a
Berlin street sign, the deterministic pipeline alone (no AI) placed the photo within 10 m of its
true GPS position, from nothing but the image link.

**The agent.** "Run AI agent" hands the evidence board and the face-blurred images to a reasoning
model that verifies hypotheses with tools: zoom and OCR a sign, geocode, find places where two
names are close, structured OpenStreetMap searches (a mosque within 100 m of a fuel station), sun and
timezone checks, weather, and follow-up lookups of URLs, domains and IPs it discovers. Brains:

```bash
skywatch brains        # what is usable here and what each needs
```

* **Claude** (`ANTHROPIC_API_KEY`) or **Gemini** (`GEMINI_API_KEY`, free tier): strongest, see images directly.
* **Local Ollama**: picks the best installed model; a text-only tool-calling model (e.g. `qwen3:8b`)
  gets a local vision helper. A coach keeps small models on track (repeated failures, duplicate calls,
  steps left; only the report tool on the last steps).
* **Scripted**: no model; writes a cited report from the deterministic evidence.

```bash
skywatch osint https://x.com/someone/status/1585341984679469056 example.com "caption" --file photo.jpg --scene public --agent
skywatch osint --file clip.mp4 --claimed-place "Kharkiv" --claimed-time 2026-03-01T10:00:00Z
```

**Satellite overpasses** (CelesTrak elements + SGP4, adapted from [God's Eye View](https://github.com/bilawalsidhu/gods-eye-view), MIT).
Which Earth-imaging satellites (Sentinel, Pléiades, Planet, Gaofen…) were above a place at a time — a
lead that open or commercial imagery of that moment may exist. Being overhead is a chance to observe,
not proof of imaging. The case agent can check this for a photo's time and place (`satellites_overhead`):

```bash
skywatch satellites --lat 28.61 --lon 77.21 --at 2024-05-12T09:30:00Z --window 2
```

**Privacy, enforced in code.** When media is present, GPS and place search are used only if the
scene is declared public (by the analyst, or by the agent after looking; "private" from either side
wins and is final). Private homes become a privacy audit. Faces are blurred in every pixel a model
sees and in every served image; personal metadata (artist, owner, serial numbers, by-lines) is
reported as present but never shown; author and account fields of posts are dropped; numbers on signs
only reveal a country code and are never looked up. There is no face recognition, people search,
username enumeration or phone/e-mail lookup.

## Verification desk: domains, links, archives, posts, media

Content and infrastructure OSINT, in the dashboard's **Verify** tab or the CLI:

```bash
skywatch domain example.com            # DNS, RDAP registration (personal data redacted), CT logs, hosting, risk signals
skywatch link "https://bit.ly/…"       # safe redirect expansion + phishing indicators (homoglyphs, lookalikes, offsite forms)
skywatch archive example.com --when 2015   # Wayback: closest snapshot + content-version timeline
skywatch verify-post <public-url> --claimed-time 2026-11-30T08:00:00Z   # metadata, archive, media, consistency findings
skywatch investigate-url <public-url> --claimed-time 2026-11-30T08:00:00Z # the AGENT verifies it: signed, cited report
skywatch provenance photo.jpg          # C2PA content credentials, AI-generation declarations, generator traces
skywatch forensics photo.jpg --out-dir out/   # JPEG quality, ELA and noise heatmaps (hints, not proof)
```

Every URL is fetched through an SSRF-safe fetcher: public IPs only, the connection is pinned to the
vetted IP, each redirect is re-checked, no cookies, and JavaScript never runs. Author and account
fields are never collected.

**Non-goals, by design:** phone-number lookup, username or account enumeration, face recognition,
locating private homes, and tracking individuals.

## Security

The platform's own attack surface is part of the design: spoofed nodes (HMAC, replay
protection, position fence), poisoned audio, spoofed ADS-B (GNSS plausibility),
prompt injection through fetched data (sanitising, untrusted envelopes, read-only tools,
citation enforcement), dashboard XSS, and feedback poisoning. See
[docs/threat_model.md](docs/threat_model.md). Adversarial cases are covered by tests
(`tests/test_agent.py`, `tests/test_ingest.py`).

## Repository

```
skywatch/
  ingest/       adsb.py · node_protocol.py · audio_events.py · replay.py
  perception/   audio_classifier.py · rfdetr_tool.py · groundingdino_tool.py · trigger.py
  fusion/       sound_delay.py · matcher.py · chaining.py · anomaly.py · calibration.py
                gnss.py · tdoa.py · crossmodal.py · feedback.py
  agent/        brain.py · investigator.py · photo.py · memory.py · report.py · sanitize.py · tools/
  imaging/      core.py · clean.py (select, enhance, privacy) · sun.py
  dashboard/    app.py · state.py · routes/ (API) · static/ (index.html, node.html, ext/ for UI extensions)
  sim/          synthetic.py · audio.py (renders a scenario to per-station WAVs)
  eval/         metrics.py · benchmark.py · gate.py (CI regression gate) · baseline.json · audio_e2e.py
docs/           architecture.md · threat_model.md · limitations.md · evaluation.md · audio-evaluation.md
tests/          unit, adversarial, API and browser smoke tests (`pytest -q`, `tests/ui/smoke.mjs`)
```

## Status and roadmap

Done: replay pipeline with metrics, Brain interface (Gemini / Ollama / scripted) with 9 tools,
dashboard with replay and review, phone node, multi-node chaining, GNSS monitor (the shipped
bold extension), self-calibration, TDOA solver, cross-modal check.

Next: measure PANNs on real recorded passes, ESP32 I2S firmware,
onset-timed events for TDOA, benchmark LLM brains with blind human grading.

License: MIT.
