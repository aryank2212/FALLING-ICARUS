# Audio end-to-end check

`sim/synthetic.py` simulates *features*: every station that can hear a source reports one
event with class probabilities and a peak time. That skips the step a real deployment
depends on, finding events in a recording. `python -m skywatch.eval.audio_e2e` closes the
gap. For each seed it:

1. renders what each station records (`sim/audio.py`): a class-specific sound for every
   aircraft, drone, transponder-off helicopter and noise event in the scenario, spherical
   spreading plus air absorption, travel time in the scenario's temperature and wind, a pink
   background, and the node's clock offset;
2. runs the extractor and classifier that `skywatch extract-audio` uses (YAMNet, which ships with
   the package; `--backend bands` for what a band-level node gets);
3. labels each extracted event with the source that is loudest at that station at the
   event's peak;
4. writes a replay session (stations.json, adsb.jsonl, events.jsonl) and scores it with the
   fusion and metrics of `skywatch eval-real`, next to the feature-level numbers for the
   same seeds and the shipped thresholds.

```
python -m skywatch.eval.audio_e2e                        # seeds 101-103, ~35 s a seed, offline
python -m skywatch.eval.audio_e2e --seeds 101,102,103,104,105 --keep out/ --out-json audio.json
```

`--keep` keeps the WAVs and sessions (`skywatch extract-audio` and `skywatch eval-real` run
on them as on a field recording). `--out-json` writes the numbers, with a flat `summary`
block for regression checks.

## Results, held-out seeds 101-105

Detection, counted per station and source. *Audible*: the source peaks at least 4 dB above
the background. *Dominant*: at its peak it is also at least 6 dB louder than everything
else the station hears at that moment, so a loudness-based extractor can be expected to
find it.

| source | audible | detected | dominant | dominant detected |
|---|---|---|---|---|
| jet | 274 | 80 | 72 | 59 |
| prop | 124 | 29 | 23 | 17 |
| helicopter | 111 | 39 | 47 | 34 |
| drone | 30 | 7 | 5 | 4 |
| noise (bird / wind / road) | 200 | 88 | 53 | 50 |

249 events extracted; 6 repeat a source, none is background alone.

Before the extractor change below, the same audio gave 48 events: 6 of the 147 dominant
aircraft passes and 30 of the 52 dominant noise events.

Fusion on the extracted events, beside the feature-level simulation of the same seeds, with the shipped
thresholds. "Before" is the band heuristic the project used until the YAMNet classifier
([audio-classifier.md](audio-classifier.md)). The classifier was never trained on rendered audio. Seeds 106-110
were run once, after every choice had been made.

| metric | feature-level sim | rendered, before | rendered, now | seeds 106-110, before | seeds 106-110, now |
|---|---|---|---|---|---|
| scored events | 690 | 249 | 249 | 284 | 284 |
| track matching F1 | 0.852 | 0.840 | 0.906 | 0.874 | 0.881 |
| unknown flag P / R / F1 | 0.542 / 0.722 / 0.619 | 0.750 / 0.286 / 0.414 | 0.588 / 0.476 / 0.526 | 0.750 / 0.261 / 0.387 | 0.500 / 0.522 / 0.511 |
| hidden objects flagged | 29/35 | 4/16 | 8/16 | 6/20 | 11/20 |
| noise false-alarm rate | 0.090 | 0.011 | 0.064 | 0.008 | 0.081 |
| ADS-B flagged unknown | 0.034 | 0.007 | 0.007 | 0.007 | 0.015 |
| acoustic class accuracy | 0.782 | 0.226 | 0.529 | 0.306 | 0.550 |
| fused class accuracy | 0.912 | 0.736 | 0.877 | 0.800 | 0.900 |

## What it showed

**The extractor missed aircraft.** It compared each frame with a 60 s rolling median. An
aircraft pass is a slow swell: a jet a few km away stays within 6 dB of its peak for a
minute or more, so the median rose with the aircraft and the pass never cleared the
threshold. It now picks loudness peaks by prominence (how far a peak stands above the dips
that separate it from louder neighbours, at least 3 dB) that are at least 6 dB above a
background floor (10th percentile over 10 minutes), and times each event at the middle of
its top 1 dB. The settings were chosen on dev seeds 1-5 (detection of dominant passes 6 %
with the old extractor, 83 % with the new one) before the held-out seeds were run.

**The feature-level benchmark is optimistic about what a station hears.** It gives every
audible pass its own event at every station. In the rendered audio of the same scenarios
only 147 of 539 audible aircraft passes stand clear of the overlapping traffic; the rest
are masked. So the audio run scores 249 events against 690. Those are the loud, close,
easy ones, which is why track matching looks better on audio. Drones are quiet (audible to
about 350 m) and usually masked, so far fewer hidden objects surface (4/16 against 26/35).
The feature-level generator and its baseline are unchanged; read its hidden-object and
unknown-flag numbers as an upper bound.

**A better classifier finds more hidden aircraft and raises more false alarms.** The old heuristic called
almost every sound a propeller aircraft and seldom flagged anything, so it had few false alarms and missed
most hidden objects. The new one flags about twice as many hidden objects, and about 6-8 % of bird, wind and road
sounds become "unknown" instead of 1 %. That is in line with the feature-level benchmark. `noise_prior` in
`FusionParams` moves along this trade-off: on dev seeds 1-6, raising it from 0.35 to 0.5 cut false alarms from
0.067 to 0.038 and recall of hidden objects from 0.53 to 0.42.

**Rendered jets are often taken for wind.** The render's jet is plain low-frequency noise with no
engine tones, which is close to what wind is. ADS-B matching corrects most of these. The sound
models are hand-made, so class accuracy here says little about real recordings.

## Limits of the render

No Doppler, ground effect, engine directivity, frequency-dependent absorption (the
spectrum does not dull with range), or refraction by wind and temperature gradients. Each source loops a
16 s block of its sound. An event's ground truth is the loudest source at its peak, so an
event that blends two sources is credited to one.
