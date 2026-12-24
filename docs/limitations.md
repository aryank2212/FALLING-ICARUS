# Limitations (read this before trusting any number)

## The evaluation is synthetic
Every metric in [evaluation.md](evaluation.md) comes from `sim/synthetic.py`. The
generator deliberately disagrees with the matcher's assumptions (audibility curve,
timing noise, speed of sound, unknown clock offsets), and thresholds are tuned on
separate seeds from the ones reported. But it is still a model of the world written
by the same author as the matcher. Real performance will be worse. The real-data
protocol in evaluation.md is how to find out by how much.

The generator also gives every audible pass its own event at every station. Rendering the
same scenarios to sound and running the real extractor on it
([audio-evaluation.md](audio-evaluation.md)) shows that most passes are masked by
overlapping traffic: about a third as many events, and far fewer hidden objects surfaced.
Treat the benchmark's hidden-object and unknown-flag numbers as an upper bound.

## Acoustic classification is the weakest link
- The simulated classifier is a confusion model. **PANNs/AST have not yet been
  measured on real aircraft recordings in this repo.**
- AudioSet has no "drone" label. Drone scores from PANNs come from proxies (buzz,
  insect, power tool) and need fine-tuning on real drone audio before they mean much.
- The browser node's band-energy heuristic (`classify_bands`) is crude. Treat it as weak evidence.
- Distant jets, props and helicopters sound alike. Wind on a phone mic sounds like a jet.

## Physics simplifications
- The loudness peak is assumed to arrive at closest approach plus travel time. Engine
  directivity (jets are loudest behind), ground reflection and refraction (temperature
  inversions) shift it, and the timing sigma absorbs that.
- Straight-line propagation at a single speed of sound. Wind is supported in
  `effective_c` but not yet wired into the matcher from the weather tool.
- Flat-earth local geometry: fine below ~50 km.

## Matching
- About 1 in 6 matched events goes to the wrong aircraft when several are in the sky at
  once (see track-matching precision). Bearing-capable nodes reduce this a lot. Single-mic
  nodes rely on timing alone.
- Aircraft that broadcast no emitter category get no class prior.
- Coverage depends on the aggregator: low-altitude helicopters and light aircraft are
  often missing from free feeds, so they show up as "unknown". That is a known and
  common false-alarm source.

## Unknown-event triage
- Precision is modest (see evaluation): roughly every other flagged event is a false
  alarm (birds, wind, mis-timed ADS-B aircraft). This is a triage aid that ranks what a
  human should look at, not a detector to act on.
- **A non-cooperative source can hide behind a real aircraft.** In the held-out
  benchmark, about a third of drone / dark-helicopter events were attributed to a
  coincidental ADS-B aircraft whose timing happened to fit. Timing-only nodes cannot
  separate them. Bearing, a second node or a camera can. The agent's open questions call
  this out, but fusion will report "matched".
- Corroboration across nodes can merge two unrelated events (e.g. birds at two nodes a
  few minutes apart look like one moving drone). The hearing-radius and max-speed checks
  reduce this but cannot eliminate it.

## Live mode
- Decisions, incidents and alerts come at least 135 s after the sound. A provisional decision can still change.
- During an ADS-B outage a real unidentified object is only listed as `unscored`: no incident, no alert.
- A phone keeps an event for 115 s. A longer loss of connection loses it, because the server refuses older events. The
  ESP32 firmware does not retry at all.
- The degraded-feed rule (under 30% of the usual aircraft count) is a guess to be tuned on real feeds, and needs three
  days of polls before it applies.
- One process, one SQLite file. The cost figures are from synthetic data, not a real deployment.

## Self-calibration
- Needs several close, confident ADS-B passes per node, so it often abstains within a
  1-hour window. It only applies offsets that are statistically significant. With noisy
  loudness peaks, residual clock error of about 1 to 2 s is typical.

## Agent
- The scripted brain uses fixed heuristics. It is a baseline and a test double, not judgement.
- LLM brains: Gemini (default chain `gemini-4-hydrogen` → `gemini-pro-latest` → `gemini-3.8-flash`)
  has been run live on one synthetic incident. It reached the correct verdict (transponder-off
  helicopter, with an unrelated drone event separated out) using 62 logged sources. It also made one
  factual error, reading an uncalibrated node's assumed clock offset as measured; the tool output
  was fixed. That is a single anecdote, not a benchmark: report quality needs labelled incidents and
  blind human grading.
- LLM investigations are slow: about 7.5 minutes for that incident with a thinking model, versus
  milliseconds for the scripted brain. Free-tier quotas for Pro-class models run out quickly; the
  fallback chain moves to the next model instead of waiting.
- Every case now has a budget (40 tool calls, 600 s by default) and lookups the brain requests together
  run in parallel. That bounds the worst case and cuts tool waiting, but the 7.5-minute figure has not
  been re-measured with a live LLM, and a model that asks for one tool per turn gains little.
- Local Qwen via Ollama is wired but has not been run here.
- Prompt-injection filtering is a regex plus capability limits. It is defence in depth,
  not a proof.
- Sentinel-2 (10 m/pixel) cannot see aircraft or drones. The tool returns a link for
  human context only.

## Vision
- A phone camera rarely sees the aircraft that was heard. With a 66 degree lens at 1920 px a jet at 3 km is about
  17 px wide, and below roughly 10 px it is not found. In simulation a fixed camera had the source in view in about one event in nine
  and did not change overall matching accuracy ([vision-evaluation.md](vision-evaluation.md)).
- RF-DETR knows "airplane" but not "helicopter" or "drone": more than half of real helicopters were missed, and drones
  were not tested. A distant aircraft is sometimes called a bird.
- No photo from a real node has been through this. Detection was measured on ordinary photos, the distance test uses real
  aircraft shrunk onto a plain sky, and the effect on matching is simulated.
- The calibration assumes a fixed camera and an undistorted picture. Wide-angle lenses bend straight lines at the edges.
- Sizes come from typical wingspans per ADS-B category, so they are good for 3x sanity checks, not measurement.
- Grounding DINO is wrapped but has not been run here.

## Photo OSINT
- Visual geolocation needs a vision brain (Gemini, or a local VL model via Ollama). The offline scripted
  brain only audits metadata and produces the cleaned copy.
- The scene gate (public vs private) relies on the model's own classification. It is enforced
  thereafter, but a wrong first call is possible.
- Face blurring covers about 95% of labelled faces in real photos, so about one in twenty is missed: mostly profiles, tiny or
  covered faces. It also blurs some things that are not faces, which can hide a sign. Optional person blur (--people
  heads|full) needs OpenCV 4 (HOG) or the vision extra. Check a cleaned image before sharing it; add regions as needed.
- Nominatim and Overpass are free shared services with strict rate limits; heavy use needs your own instance.

## Verification desk (infrastructure and media OSINT)
- Error level analysis cannot tell a pasted region from simply the sharpest object in a photo:
  one in-focus subject on a blurred background looks like a splice. "localized" results are
  pointers for a human, not findings. Detail-driven patterns are labelled "diffuse".
- ELA thresholds were tuned on synthetic splices plus four real photos. Real-world rates need a
  labelled set of real edited and unedited images.
- C2PA validation needs the optional `c2pa-python` package. Without it a manifest is "detected,
  not validated". Absence of provenance proves nothing, because platforms strip metadata.
- crt.sh and the Wayback Machine are free, shared and sometimes slow or flaky. Results can be
  partial, and errors are reported per section.
- The shadow check turns image directions into compass bearings through one reference line the
  analyst measured on a map; an error there shifts the azimuth one-for-one. Elevation from shadow
  length assumes overhead or rectified imagery and flat ground, so leave it blank for oblique
  street-level photos. A match only means "not ruled out": the same shadow repeats on other dates.

## OSINT workbench
- Without a vision model the pipeline only knows what metadata and OCR can read. A photo with no
  GPS and no legible text gets country-level priors at best; scene understanding (architecture,
  vegetation, road furniture, landmarks) needs Claude, Gemini or a local vision model.
- OCR is Tesseract with classical scene-text detection. It reads clear signs (on a real Berlin
  street-sign photo it read one of two signs correctly) but misses stylised, angled, small or
  low-contrast text, and non-Latin scripts need the language packs in `data/tessdata`.
- Gazetteer matches are only as good as OpenStreetMap and Nominatim's ranking. Common names
  (chain stores, "Main Street") match in many places; candidate radii for streets are at least
  400 m because a name does not say which segment. Pairs of names are far more specific.
- The public Overpass servers rate-limit and fail for minutes at a time; co-occurrence then falls
  back to gazetteer pairing, which misses names with more than ~25 matches. A self-hosted Overpass
  (`SKYWATCH_OVERPASS_URL`) removes the limit.
- Post metadata without login is partial by design: Instagram, Threads, Facebook and LinkedIn give
  only the time decoded from the ID; X gives the oEmbed text and date. IDs carry the time the
  platform assigned, which is not necessarily when the media was captured.
- HEIC photos are not decoded (convert to JPEG first). Video GPS comes only from container tags;
  social-media copies have none.
- Small local models (8B) follow the method and cite sources but are overconfident and miss visual
  details; a 1B vision helper (moondream) describes scenes coarsely. Treat their location claims as
  leads. The coach stops loops; it does not make a small model accurate.
- The real-world check so far is a handful of public photos and links, not a benchmark.

## Engineering
- Dashboard login is one shared token with a self-declared analyst name, not per-user accounts. Use an identity-aware
  proxy if analysts must be individually authenticated.
- Node health is inferred from missed aircraft, because nodes send no heartbeat. Where few aircraft pass, a dead node can
  only be shown as "quiet". It was tested on synthetic sessions only.
- SQLite (cases.sqlite, WAL) and a single process. Fine for a few nodes, not for a city-wide mesh.
- The ESP32 firmware (firmware/esp32-node) has not been compiled or run on hardware in CI; only its signed-payload builder is tested (on the host). Federated learning is a prototype on synthetic stand-in clips.
