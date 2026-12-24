# Architecture

```mermaid
flowchart LR
  subgraph Ingest
    A1[ADS-B poller<br/>adsb.lol / airplanes.live / OpenSky] --> S[(ADS-B store<br/>SQLite)]
    N1[Phone node /node<br/>mic + GPS + clock sync] -->|signed JSON| G[Node gateway<br/>HMAC, replay, fence]
    N2[ESP32 / recorder WAV] --> X[extract-audio] --> G2[events.jsonl]
    SIM[Synthetic twin<br/>sim/synthetic.py] -.ground truth.-> EV
  end
  subgraph Perception
    AC[Audio classifier<br/>PANNs or band heuristic]
    TR{Trigger gate} --> RF[RF-DETR keyframes]
    TR --> GD[Grounding DINO on demand]
  end
  subgraph Fusion
    SD[Sound-delay solver<br/>t_e + R/c = t_obs] --> M[Probabilistic matcher<br/>time, range, class, bearing vs null]
    M --> CH[Multi-station chaining]
    M --> CAL[Self-calibration]
    M --> AN[Unknown triage<br/>incidents + corroboration]
    GN[GNSS plausibility<br/>+ interference map]
  end
  subgraph Agent
    B[Brain interface<br/>Gemini / Ollama Qwen / Scripted] <--> L[Investigation loop<br/>allowlist, validation, budget]
    L <--> T[Read-only tools<br/>adsb_history, registry, weather,<br/>osm, gnss, node_health, sentinel]
    L --> CG[(Claim graph<br/>sources + claims)]
    CG --> R[Report writer<br/>citations enforced]
  end
  G --> AC --> EV[(events)]
  G2 --> EV
  S --> M
  EV --> TR
  EV --> M
  S --> GN
  AN --> L
  R --> D[Dashboard<br/>map, timeline, replay, review]
  D -->|confirm / reject / annotate| FB[(feedback log)] -.suggests.-> M
```

## Data flow for one event

1. **Detect.** A node sees a loudness peak 6 dB above its rolling noise floor for at least 3 s.
   It sends time (synced to the server, NTP-style), GPS and 8 band levels or class
   probabilities, signed with its key. Raw audio stays on the node.
2. **Verify.** `NodeGateway` checks signature, timestamp window, nonce, sequence, position
   fence and schema. Keys can be rotated and revoked while it runs (`skywatch nodes`).
3. **Classify.** If the node sent only band levels, the server's heuristic classifier turns
   them into class probabilities. Recordings go through PANNs when installed.
4. **Score.** For each ADS-B track near that time, `score_candidate`:
   - finds the closest point of approach (CPA) and predicts when its sound arrives
     (`t_cpa + R/c`). That arrival is the expected loudness peak;
   - computes log-likelihoods for timing (sigma grows with range), audibility at that
     range for the track's class, acoustic-class agreement with the ADS-B emitter category, and
     bearing (bearing-capable nodes) to the aircraft's **emission** position;
   - a null hypothesis "no ADS-B source" competes with all tracks at a tunable relative rate.
5. **Decide.** `decide` turns these into posteriors: `matched` (best track),
   `unknown` (null wins), or `noise` (acoustics say not an aircraft). Scoring and
   deciding are separate functions, so threshold replay is instant.
6. **Chain and calibrate.** Matches of one aircraft at several nodes combine. Confident
   matches estimate each node's clock offset, applied only when significant.
7. **Triage.** Unknowns are grouped into incidents. Detections at different nodes that one
   physically plausible source could explain (class max speed, hearing radius) corroborate
   each other and raise priority.
8. **Investigate.** The agent receives the incident as structured data (source S1). It
   calls read-only tools, every result is logged as a graded source and wrapped as
   untrusted data, and it submits a report. The loop rejects reports without alternatives
   or with fewer than 3 evidence tools, and strips uncited claims.
   Lookups requested in the same turn run in parallel when the tools are read-only, and
   a per-case budget (turns, tool calls, wall-clock time) bounds every investigation.
9. **Review.** The analyst sees the report with clickable sources and confirms, rejects
   or annotates. Feedback produces threshold *suggestions* only.

## Live mode

`skywatch serve --live` runs the same fusion one event at a time (`skywatch/live.py`), with a fixed amount of work per
event and nothing lost on a restart.

1. **Accept.** The event is committed to SQLite, then answered. If the answer gets lost, the phone sends the same signed
   bytes again and gets the stored result; if the event could not be stored it gets a 503 and retries (for up to 115 s).
2. **Provisional decision** at once, for the map.
3. **Final decision** 135 s after the sound (`SKYWATCH_SETTLE_S`): the gateway accepts events up to 120 s late, and by then
   the ADS-B track around the event is complete. Events are finalised in time order, so arrival order does not matter and
   the result equals batch fusion with the same parameters and clock offsets (`tests/test_live_engine.py`). The optional
   cross-event modes (one-to-one, joint) look at events within 5 minutes only, so they can differ from batch.
4. **Chains and incidents** grow from final decisions only. An incident gets a permanent ID (`INC-20261223-0007`) and never
   merges or renumbers. The automatic agent queue gets it once it is closed; alerts go out as soon as it is final, and an
   undelivered alert is sent again (10 tries, 1 min to 1 h apart).

**Coverage.** Every ADS-B poll is logged, failures included. If there was a gap of more than 60 s around the time of a
sound, or far fewer aircraft than usual at that hour (under 30% of the week's median), an event that matches nothing is
`unscored`, not `unknown`: it is listed but never becomes an incident or an alert. After three failed polls the poller
switches to a second keyless provider (`ADSB_FALLBACK`; it receives the same coordinates and radius as the first), and
retries the first choice every 10 minutes.

**Parameters.** In live mode Replay previews what other settings would have decided. "Use for new events" stores them as a
new version used from then on; earlier decisions keep the version they were made with.

**Investigations** run in a background queue (`dashboard/jobs.py`). `POST /api/investigate/{id}` answers with the report if
it is ready within 10 s, otherwise with 202 and a job. Unfinished live jobs resume after a restart.

Cost per event on synthetic data (`skywatch live-bench`, 24 h, 3,343 events, median, 4-core cloud VM): 7 ms on arrival and
11 ms for the final decision, the same in the first and last four hours.

| setting | default | meaning |
|---|---|---|
| `SKYWATCH_SETTLE_S` | 135 | seconds before a decision is final |
| `SKYWATCH_LIVE_HOURS` | 24 | hours kept in memory; everything stays in the database |
| `ADSB_FALLBACK` | the other keyless provider | `none` to never ask a second service |
| `SKYWATCH_RETENTION_DAYS` | unset (keep all) | delete older ADS-B positions, except around incidents |

## Is a node still working?

Nodes send only sounds, so a dead microphone and a quiet sky look the same. `skywatch/node_health.py` uses ADS-B to tell
them apart: every aircraft that passes close enough to be clearly audible is a test. A node that has missed at least three
in a row, where chance is an unlikely explanation given how often it heard such passes before, is shown as "not
responding". With few aircraft around it is only "quiet".

On 30 synthetic one-hour sessions no working node was called dead in 900 checks. When a node was stopped at half time, it
was found in 89 of 90 cases, after 15 minutes in the median and 30 at most (checked every 5 minutes, 45 aircraft an hour).
A quieter sky takes longer.

## Why sound-delay correction matters
A jet at 10 km slant range is heard about 29 s late, and in that time it has flown about 7 km.
Matching on arrival time alone points at the wrong place and the wrong time. On the held-out
synthetic benchmark, turning the correction off drops track-matching F1 sharply (see
evaluation.md, "Ablation").

## Module map

| path | role |
|---|---|
| `skywatch/models.py` | Station, Track, AcousticEvent, class taxonomy, ADS-B category → class |
| `skywatch/ingest/` | ADS-B poller/store/recorder, signed node protocol, WAV event extraction, replay sessions |
| `skywatch/perception/` | audio classifier (PANNs / heuristic), RF-DETR, Grounding DINO, trigger gate |
| `skywatch/fusion/` | sound delay, matcher, chaining, anomaly triage, calibration, GNSS monitor, TDOA, cross-modal, feedback |
| `skywatch/pipeline.py` | runs fusion end-to-end over a whole session; `redecide` for instant replay |
| `skywatch/live.py` | the live engine: one event at a time, final after a settle window, resumes from `storage.py` |
| `skywatch/agent/` | Brain backends, investigation loop, tools, sanitizer, claim graph, report contract |
| `skywatch/dashboard/` | FastAPI API + single-page dashboard + phone node page |
| `skywatch/sim/` | synthetic scenario generator (digital twin, feature level) |
| `skywatch/eval/` | metrics and the dev/test benchmark |

## Bold extensions status

| # | extension | status |
|---|---|---|
| 1 | TDOA mesh | onset-timed events fused into fixes with 95% ellipses (`fusion/tdoa_fusion.py`, 3-D solve with a height prior), drawn on the map and exported. Synthetic 250 m GPS-timed mesh: median error 0.6-2.4 m, 95-100% of truths inside the ellipse (`skywatch tdoa-demo`). Real nodes still need GPS-PPS onset timing |
| 2 | GNSS spoofing/jamming monitor | **shipped**: kinematic plausibility, integrity map, agent tool, dashboard tab, benchmarked |
| 3 | Non-cooperative object awareness | core of the triage flow (unknown = aircraft-like, no ADS-B) |
| 4 | Digital twin / synthetic data | feature-level generator with ground truth. PX4/Gazebo and audio mixing not built |
| 5 | Self-calibration | per-session significance test, plus a persistent per-node Bayesian clock belief for live nodes (`fusion/clock_prior.py`): over 14 synthetic 30-min sessions mean clock error 2.09 s per-session vs 1.37 s with priors (`skywatch clock-study`) |
| 6 | Explainable reports | timeline, evidence table, hypotheses ruled out, open questions, source log |
| 7 | Federated learning | prototype (`perception/federated.py`): nodes train the shared linear probe locally and send only weights; coordinate-wise trimmed mean. Synthetic: one weight-scaling attacker takes FedAvg to 0% accuracy, trimmed mean stays at 100% (`skywatch federated-demo`). No secure aggregation or differential privacy |
| 8 | Cross-modal verification | a node photo is gated, searched for aircraft with RF-DETR (whole frame plus overlapping tiles, `perception/rfdetr_tool.py`) and turned into evidence for matching (`fusion/crossmodal.py`): every aircraft is compared with where it was **when the photo was taken**. The effect is capped, so sound and ADS-B can overrule a camera. Needs a calibration, see [Cameras](#cameras) |

## Negative results worth keeping

- **Joint multi-node likelihood (#9, `fusion/joint.py`).** Crediting a candidate track with corroboration from
  other nodes (capped, positive-only log Bayes factors for the same pass) made matching worse at every weight on
  the dev seeds (track F1 0.839 at w=0, 0.824 at 0.25, 0.783 at 0.5): a busy track heard confidently at one node
  gains credit at every node, also for the wrong peak there. Dev tuning picks w=0, so it ships off; the code stays
  for real multi-node data, where per-node timing noise may differ. A better joint model would score the relative
  arrival times between nodes, not the presence of the track.

## Extension points

New features plug in without editing shared files, so parallel work does not collide:

| surface | add a file | contract |
|---|---|---|
| CLI | `skywatch/commands/<name>.py` | `register(sub)` adds argparse subcommands; duplicate names fail loudly |
| API | `skywatch/dashboard/routes/<name>.py` | `register(app, ctx)`; `ctx` has `state`, `brain_kind`, `data_dir`, `incident()`, `is_image()` |
| UI | `skywatch/dashboard/static/ext/<name>.js` | loaded in name order; use `window.SKY` (`addTab`, `onState`, `onDraw`, `addReportAction`, `addIncidentSection`, `openIncident`, `api`, `post`, `esc`, `showDialog`) |

CI runs `tests/ui/smoke.mjs` in a real browser with a fixture extension. It fails on any page or console
error, and is hermetic: map tiles are stubbed. `tests/ui/operator.mjs` walks through an
operator's tasks and the read-only demo with every other host blocked.

## Cameras

A node may add one photo to an event: `image_crop_b64`, the whole camera view as a JPEG of at most 64 KB, and
`image_t`, when it was taken. The phone page does this when "Also send one photo" is ticked (off by default).

1. The event is stored and answered first. The photo waits in memory for the camera worker
   (`vision_link.KeyframeWorker`), which runs the detector outside the dashboard lock, one photo per node per 10 s.
2. Only the boxes, the time and the calibration are kept, as `camera` on the event. **The pixels are dropped**; they
   never reach the disk, the database, a report or a language model. People in the photo are not reported.
3. The event is decided again provisionally, and the final decision after the settle window includes the camera. A
   photo that is examined after the final decision changes nothing.

For each candidate the camera adds `ll_camera`, limited to +-3. A box where the aircraft should be supports it. An
aircraft that should have been visible and was not found counts against it, mildly, because clouds hide aircraft, and
not at all in the dark. A box that no ADS-B aircraft explains favours "unknown". `use_camera: false` switches it off.

Calibration is `cameras.json` in the data directory:

```bash
skywatch camera set phone-1 --heading 210 --elevation 35 --hfov 66      # compass and level; assumes 8 degrees of error
skywatch camera fit phone-1 --size 1920x1080 --hfov 66 \
    --sun 412 220 2026-06-21T10:00:00Z --sun 980 180 2026-06-21T11:00:00Z  # where the sun was in two photos
skywatch camera fit phone-1 --from-traffic --hfov 66                    # from detections and ADS-B, after 6 or more
skywatch camera list
```

`fit` refuses when the sightings do not settle the question. Calibrate again after moving or turning the phone.
Install the detector with `pip install 'skywatch[vision]'`; for a machine without internet, set
`SKYWATCH_RFDETR_WEIGHTS` to a downloaded checkpoint. Measured results: [vision-evaluation.md](vision-evaluation.md).
