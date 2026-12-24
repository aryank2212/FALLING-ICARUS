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
3. **Final decision** 195 s after the sound (`SKYWATCH_SETTLE_S`): the gateway accepts events up to 120 s late, and by then
   the ADS-B track around the event is complete. Events are finalised in time order, so arrival order does not matter and
   the result equals batch fusion with the same parameters and clock offsets (`tests/test_live_engine.py`). Joint
   association weighs an event against those within 60 s of it at its node, in batch and live alike. The older optional
   modes (one-to-one, joint weight) look at events within 5 minutes only, so they can differ from batch.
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

Cost per event on synthetic data (`skywatch live-bench`, 24 h, 3,343 events, median, 4-core cloud VM): 5 ms on arrival and
15 to 18 ms for the final decision, which scores the events around it again (95% take under 40 ms). Neither grows with
history by more than a few ms from the first four hours to the last.

| setting | default | meaning |
|---|---|---|
| `SKYWATCH_SETTLE_S` | 195 | seconds before a decision is final |
| `SKYWATCH_LIVE_HOURS` | 24 | hours kept in memory; everything stays in the database |
| `ADSB_FALLBACK` | the other keyless provider | `none` to never ask a second service |
| `SKYWATCH_RETENTION_DAYS` | unset (keep all) | delete older ADS-B positions, except around incidents |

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
| `skywatch/fusion/` | sound delay, matcher, joint association, chaining, anomaly triage, calibration, GNSS monitor, TDOA, cross-modal, feedback |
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
| 8 | Cross-modal verification | wired end to end (`perception/vision_link.py`): a node keyframe is gated, run through RF-DETR (airborne classes only), and checked against the matched aircraft's bearing and range using `<data_dir>/cameras.json`; mismatches are noted on the event, results at `/api/vision`. Keyframes are dropped after processing |

## Joint association

`fusion/association.py` explains all of a node's events together. Every event has exactly one cause: an ADS-B
track pass, an aircraft without ADS-B, or noise. A pass causes at most one event. Belief propagation gives the
probability of each cause. It replaced deciding each event alone, which gave one aircraft to several events and
only cut noise on the classifier output. In live mode a new event is weighed together with the node's events of
the last 15 minutes, so an earlier match can be revised when a better-fitting event arrives.
An aircraft is only named when p(noise) is below `match_noise_limit` (0.2), a stricter limit than the one for asking
a human to look (`noise_posterior`). With a single limit, faint noise on rendered audio was matched to passing aircraft.
`FusionParams(joint_association=False)` restores the older matcher. Numbers for four kinds of sky are in
[evaluation.md](evaluation.md).

## Negative results worth keeping

- **Hungarian one-to-one assignment (#8, `fusion/assignment.py`).** It gives the fewest wrong-aircraft matches,
  but keeps no probabilities: the event that loses its aircraft falls to "unknown", which raised noise false alarms
  from 9% to 12%. Joint association replaced it.
- **A perfect clock.** Giving the matcher the true clock offsets on 24 dev seeds changed track F1 by less than 0.003.
  Loudness-peak picking dominates the timing error, so better clock estimates will not reduce wrong matches.
- **Loudness as a range cue.** SNR raised track F1 by 0.009 at best with 6 dB of added level noise and left
  wrong-aircraft matches almost unchanged (148 to between 141 and 144). The simulator's loudness depends on range alone, and real
  microphones are uncalibrated, so it is not used.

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
| UI | `skywatch/dashboard/static/ext/<name>.js` | loaded in name order; use `window.SKY` (`addTab`, `onState`, `onDraw`, `addReportAction`, `api`, `post`, `esc`, `showDialog`) |

CI runs `tests/ui/smoke.mjs` in a real browser with a fixture extension. It fails on any page or console
error, and is hermetic: map tiles are stubbed and Leaflet is served from npm.

