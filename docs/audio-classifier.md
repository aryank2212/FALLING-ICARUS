# Audio classifier

What tells a jet, propeller aircraft, helicopter, drone, bird, wind and road traffic apart, and how
well it does on **real recordings**. Results on rendered (synthetic) audio are separate, in
[audio-evaluation.md](audio-evaluation.md).

## What it is

`classify_clip` runs [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet),
a small network Google trained on AudioSet (Apache-2.0), and feeds its 1024-number description of the
clip to a linear classifier trained here. It ships with the package (7.5 MB), runs on OpenCV, which
is already a core dependency, and takes well under a second for a 10 s clip on one CPU core.

* The clip is resampled to 16 kHz and scaled to a fixed loudness first, so a quiet recording is not
  mistaken for silence.
* An eighth class, "other" (rain, insects, machinery, sirens...), is learned and then spread evenly over
  bird, wind and road. Nothing downstream needs to know it, and it still counts as "not an aircraft".
* Nodes that send only 8 band levels (the phone page, the ESP32) get `classify_bands`, a small
  classifier trained on the same recordings. Treat it as weak evidence.
* `skywatch train-probe` trains your own classifier on your own labelled clips, on the same features by
  default. It is used automatically when its file exists.

## Results on real recordings

218 recordings of the seven classes, plus 572 recordings of other sounds. Every prediction comes from a
model that never saw that recording. For drones it never saw the dataset either: each drone corpus is
tested by a model trained without it. Averages weigh each class equally, and each recording once.

*Clean* is the clip as recorded. *12 dB* and *6 dB* simulate a distant source: air absorption, then
real countryside background that much quieter than the source. No model trained on that background.

| | previous heuristic | 8 bands, trained | YAMNet (default) |
|---|---|---|---|
| Right class of 7, clean | 0.23 (0.18-0.29) | 0.32 (0.27-0.37) | **0.70** (0.63-0.78) |
| Right class of 7, 12 dB | 0.27 (0.20-0.34) | 0.34 (0.26-0.42) | **0.56** (0.50-0.63) |
| Right class of 7, 6 dB | 0.25 (0.19-0.32) | 0.32 (0.24-0.38) | **0.44** (0.39-0.49) |
| Right aircraft type of 4, clean / 12 dB / 6 dB | 0.39 / 0.42 / 0.34 | 0.37 / 0.44 / 0.40 | **0.64 / 0.53 / 0.42** |
| Aircraft heard as aircraft, clean / 12 dB / 6 dB | 0.64 / 0.80 / 0.77 | 0.34 / 0.77 / 0.68 | 0.92 / 0.63 / 0.56 |
| Other sounds heard as aircraft, clean / 12 dB / 6 dB | 0.39 / 0.48 / 0.48 | 0.33 / 0.38 / 0.37 | **0.14 / 0.14 / 0.21** |
| Log loss (a uniform guess scores 1.95), clean / 12 dB / 6 dB | 2.42 / 2.30 / 2.09 | 1.75 / 1.60 / 1.67 | **0.94 / 1.33 / 1.53** |

Brackets are 95 % bootstrap intervals over recordings. Chance is 0.14 for 7 classes and 0.25 for 4.

The previous heuristic's probabilities were worse than a uniform guess: it was often confidently wrong,
and fusion took it at its word.

Share of recordings recognised, YAMNet:

| | jet | prop | helicopter | drone | bird | wind | road |
|---|---|---|---|---|---|---|---|
| recordings | 7 | 13 | 45 | 33 | 59 | 26 | 35 |
| clean | 0.43 | 0.50 | 0.69 | 0.74 | 1.00 | 0.60 | 0.94 |
| 12 dB | 0.14 | 0.29 | 0.55 | 0.66 | 0.92 | 0.61 | 0.73 |
| 6 dB | 0.14 | 0.00 | 0.45 | 0.60 | 0.92 | 0.39 | 0.60 |

## What this does not show

* **Jets and propeller aircraft are barely measured.** There are 7 jet and 13 propeller recordings, several of
  the latter from air shows, and which is which was read off each recording's title. One recording moves the
  jet figure by 0.14. More labelled passes are the most useful thing anyone could add.
* **Distant aircraft are still hard.** Of the four aircraft types, only helicopters and drones survive a 6 dB background.
* Distance is simulated on clips recorded fairly close by. There are no recordings from SKYWATCH nodes yet.
* "Road" was learned mostly from single engines, not from the steady roar of a motorway.
* About 15 variants were compared on these same recordings before settling on this one, which flatters the
  result a little. The settings were not tuned further for the table above.
* PANNs CNN14 was not measured: its weights could not be downloaded where this was run.

## Data and licences

| corpus | used for | terms |
|---|---|---|
| ESC-50 | all but drones | clips under CC0 or CC BY for training; NonCommercial and Sampling+ clips for testing only |
| Drone Detection Dataset (Svanstrom et al.) | drones, helicopters, background | CC0 |
| FPV drone audio (R. Saarmets) | drones, garden machinery, ambience | CC BY 4.0 |
| Batear Datasets | test background only | MIT |

Credits: [AUDIO_TRAINING_DATA.md](../skywatch/data/models/AUDIO_TRAINING_DATA.md). AeroSonicDB has far more aircraft but
is NonCommercial, so it could be used for testing, not for training weights that ship under MIT.

## Reproduce

`tools/export_yamnet.py` converts the published weights, and `tools/train_audio.py` downloads nothing: its
docstring lists the four repositories to clone. It retrains, prints the numbers above and rewrites the shipped files.
