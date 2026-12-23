# Roadmap

## 15 limitations that can be fixed

| # | limitation | fix |
|---|---|---|
| L1 | No CI. Tests only run when someone remembers. | GitHub Actions: tests, lint and a benchmark regression gate on every PR. |
| L2 | Evaluation is synthetic only. | Real-data capture and labelling kit, dataset card, and a loader for recorded sessions. |
| L3 | The acoustic classifier is unmeasured, and AudioSet has no drone class. | Synthetic audio renderer plus a trained linear probe on embeddings, with a measured confusion matrix. |
| L4 | Wind is computed but not used by the matcher. | Weather-driven, bearing-dependent speed of sound in the timing model. |
| L5 | About 18% of matches go to the wrong aircraft when skies are busy. | Global one-to-one assignment per node (Hungarian), so one pass cannot explain two peaks. |
| L6 | A non-cooperative source can hide behind a real aircraft. | Joint multi-node likelihood and residual consistency checks. |
| L7 | Self-calibration abstains over short windows. | Bayesian calibration that carries across sessions. |
| L8 | TDOA is solved but never wired in. | Onset-timed events and TDOA fixes in fusion and on the map. |
| L9 | LLM investigations are slow (about 7.5 min) and have no budget. | Tool-call and wall-clock budgets, plus a per-case tool cache. |
| L10 | LLM report quality is unbenchmarked. | Incident benchmark with simulated ground truth: verdict accuracy, calibration, citation precision. |
| L11 | Reports can be altered after the fact. | Ed25519-signed reports and a hash chain over the evidence (chain of custody). |
| L12 | The photo scene gate (public or private) relies on the model alone. | Independent local second opinion; any disagreement resolves to private. |
| L13 | The dashboard has no authentication, and state is lost on restart. | Token auth, CSRF protection, rate limits, an audit log, and SQLite persistence. |
| L14 | OSINT covers aircraft and photos only. | Infrastructure OSINT: domains (DNS, RDAP, certificate transparency), links (safe redirect expansion, phishing signs), web archives, public-post verification, C2PA and image forensics. |
| L15 | No hardware or deployment path. | ESP32 firmware, Docker image, and alert webhooks. |

## Plan (v1)
Fix L1, L4, L5, L9, L11, L13 and L14 first: they are cheap, measurable, and remove real failure modes.
Then L2/L3 (data), L7/L8 (timing), L10 (agent benchmark), L12, L15.

## Bolder plan (v2)
- **Prove it on real skies.** Publish an open, labelled dataset of real passes (ADS-B plus audio), and report the benchmark on it next to the synthetic numbers.
- **From "heard" to "located".** Sync nodes to GPS PPS for sub-millisecond time, so TDOA localises low-flying drones to tens of metres and draws error ellipses on the map.
- **Physics-faithful digital twin.** Render synthetic audio with Doppler shift, spherical spreading, ISO 9613 atmospheric absorption and real background noise. Train the classifier on it and measure transfer to real recordings.
- **Agent you can audit in court-style detail.** Signed reports, a hash-chained evidence log, a prompt-injection red-team corpus in CI, and a public leaderboard of brains (accuracy, calibration, latency, cost).
- **Verification desk.** One case type covers images, links, domains and public posts, with provenance graphs, C2PA credentials, forensics hints and archive timelines. It verifies *content and infrastructure*, never profiles people.

## Non-goals (by design)
Phone-number lookup, username or account enumeration, face recognition, locating private homes, and tracking individuals. The platform verifies places, aircraft, content and infrastructure only.

## PR plans (52)
Status: ✅ merged · 🚧 in progress · ⬜ planned

### Foundation
1. ✅ CI: GitHub Actions running pytest on 3.11 to 3.13 (L1)
2. ✅ Lint: ruff config and fixes, run in CI (L1)
3. ✅ Type checks: mypy on fusion/ and agent/ (L1)
4. ✅ Reproducible installs: uv lockfile (L1)
5. ✅ Secret scanning: gitleaks in CI (L13)
6. ✅ Community files: SECURITY.md, CONTRIBUTING.md, issue and PR templates

### Fusion
7. ✅ Wind-aware sound speed from weather in the matcher (L4)
8. ✅ Global one-to-one event↔track assignment per node (L5)
9. ✅ Joint multi-node likelihood for chained matches (L6) (built and measured; hurt on dev, ships off: see architecture.md)
10. ✅ Bayesian persistent self-calibration (L7)
11. ✅ Onset-timed events and TDOA fixes in fusion and on the map (L8)
12. ✅ Doppler-shift cue for speed and class (L3)
13. ✅ Posterior calibration: reliability diagram and temperature scaling (L10)
14. ✅ GeoJSON/KML export of tracks, incidents and TDOA fixes

### Simulation and evaluation
15. ⬜ Synthetic audio renderer: Doppler, spreading, ISO 9613 absorption, noise beds (L3)
16. ✅ Classifier training pipeline (embedding plus linear probe) (L3)
17. ✅ Real-data capture and labelling CLI (L2)
18. ✅ Dataset card and session loaders (L2)
19. ✅ Incident-agent benchmark with simulated ground truth, calibration, citation precision and a CI gate (L10)
20. ✅ Benchmark regression gate in CI (L1)
21. ✅ Brain leaderboard: accuracy, latency, cost (L10)

### Perception
22. ✅ PANNs evaluation harness and class-map tuning (L3)
23. ✅ Keyframe ingestion from nodes and RF-DETR gating end to end
24. ✅ Cross-modal check wired into fusion with a camera calibration file

### Agent
25. ✅ Budgets: max tool calls, wall-clock timeout, parallel tool execution (L9)
26. ✅ Per-case tool-result cache, kept for an hour across reruns of a case (L9)
27. ✅ Signed reports (Ed25519) and evidence hash chain (L11)
28. ✅ Standalone HTML report export
29. ✅ Prompt-injection red-team corpus run in CI (L11); recorded investigations replayed offline
30. ⬜ Local scene-gate second opinion; disagreement means private (L12)
31. ⬜ Ollama vision photo mode tested and documented

### Infrastructure OSINT (verification desk)
32. ✅ Safe fetcher: SSRF guard, per-hop redirect checks, size and time caps, no cookies (L14)
33. ✅ Domain OSINT: DNS over HTTPS, RDAP with personal-data redaction, crt.sh (L14)
34. ✅ Link analysis: redirect chain, shortener, punycode/homoglyph, phishing indicators (L14)
35. ✅ Web archive: Wayback availability and CDX timeline (L14)
36. ✅ Public-post verification case: URL metadata, media and archive, no account profiling (L14)
37. ✅ C2PA / content-credentials detection in images (L14)
38. ✅ Image forensics hints: error level analysis, JPEG quantisation tables, double compression (L14)
39. ✅ Reverse-image search hand-off links for the analyst (no scraping) (L14)
40. ✅ Shadow-measurement tool: analyst marks shadow and object, gets a sun-azimuth check
41. ✅ Offline script and language detection for captions and OCR'd signs
42. ✅ Verification desk tab in the dashboard (L14)

### Security and operations
43. ✅ Dashboard auth: token sessions, CSRF, rate limiting (L13)
44. ✅ Analyst audit log (L13)
45. ✅ SQLite persistence for incidents, reports and feedback with migrations (L13)
46. ✅ Docker image and compose file (L15)
47. ✅ Alert webhooks (ntfy/Slack) for high-priority incidents, for human review (L15)
48. ✅ ESP32 I2S firmware and flashing guide (L15)
49. ✅ Federated learning prototype with trimmed-mean aggregation
50. ✅ GNSS interference time-series and export
51. ✅ Live-mode auto-investigation queue with budget (L9)
52. ✅ Face-blur recall: flipped-profile pass and person-region option (L12)

### Extras (beyond the 52 plans)
53. ✅ Honest brain naming: reports never claim a model that did not answer
54. ✅ Extension architecture: CLI, API and UI plugins so parallel work does not collide
55. ✅ Browser smoke test in CI (hermetic; fails on any page or console error)
56. ✅ Agent verification case: the investigation agent uses the domain, link, archive and post tools
57. ✅ OSINT workbench: one case for any mix of photos, videos, posts, links, domains, IPs and text;
    scene-text OCR (23 languages), deep metadata, post-ID times, public post metadata, URL unfurling,
    infrastructure intel, location fusion with map links, timeline and authenticity; an agent over the
    evidence (Claude, Gemini, local Ollama with a vision helper and a coach, or scripted). A brand or
    company name is treated as a weak lead, not a location, and the engine refuses to guess a place
    without corroboration.
58. ✅ Satellite overpasses (CelesTrak + SGP4, adapted from God's Eye View, MIT): which Earth-imaging
    satellites were overhead at a place and time; CLI, a case-agent tool, vectorised over the catalogue.
59. ✅ Read-only demo that replays a session for people without hardware (`skywatch demo --read-only`)
60. ✅ Node health: a node that misses aircraft it should have heard is reported as not responding
61. ✅ Deployment: config file, health checks, Prometheus metrics, JSON logs, HTTPS service, backup and restore,
    release workflow (docs/deployment.md)
