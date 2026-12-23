# Audio end-to-end check

`sim/synthetic.py` simulates *features*: every station that can hear a source reports one
event with class probabilities and a peak time. That skips the step a real deployment
depends on, finding events in a recording. `python -m skywatch.eval.audio_e2e` closes the
gap. For each seed it:

1. renders what each station records (`sim/audio.py`): a class-specific sound for every
   aircraft, drone, transponder-off helicopter and noise event in the scenario, spherical
   spreading plus air absorption, travel time in the scenario's temperature and wind, a pink
   background, and the node's clock offset;
2. runs the extractor and classifier that `skywatch extract-audio` uses (band heuristic by
   default, so no extras are needed);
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

Fusion on the extracted events, beside the feature-level simulation of the same seeds
(shipped thresholds `null_prior=0.25, unknown_threshold=0.6, noise_threshold=0.55`):

| metric | feature-level sim | rendered audio |
|---|---|---|
| scored events | 690 | 249 |
| track matching P / R / F1 | 0.800 / 0.810 / 0.805 | 0.860 / 0.873 / 0.867 |
| unknown flag P / R / F1 | 0.541 / 0.611 / 0.574 | 0.857 / 0.286 / 0.429 |
| hidden objects flagged | 26/35 | 4/16 |
| noise false-alarm rate | 0.100 | 0.000 |
| ADS-B flagged unknown | 0.018 | 0.007 |
| acoustic class accuracy | 0.782 | 0.226 |
| fused class accuracy | 0.880 | 0.723 |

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

**The band heuristic is close to chance on this audio** (0.226 class accuracy over four
aircraft classes). Fusion with ADS-B categories brings it to 0.723. The sound models are
hand-made, so this says little about real recordings either way; PANNs was not run here
(`--backend panns` needs the `audio` extra).

## Limits of the render

No Doppler, ground effect, engine directivity, frequency-dependent absorption (the
spectrum does not dull with range), or refraction by wind and temperature gradients. Each source loops a
16 s block of its sound. An event's ground truth is the loudest source at its peak, so an
event that blends two sources is credited to one.
