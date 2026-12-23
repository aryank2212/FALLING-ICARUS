# Recorded investigations

`skywatch replay-case <file> --check` re-runs each one through the current loop, offline, and compares the
report with the one stored in the file. After an intended change, review the differences and accept them with
`--update`.

| file | brain |
|---|---|
| `scripted.json` | the scripted brain, seed 7 |
| `model-style.json` | **hand-written turns**, not a real model: parallel calls, a repeated call, bad arguments, a wrong citation that is bounced and then corrected |
| `talked-round.json` | `CitingBrain` from the red team: a misleading verdict with valid citations |

No recording from a hosted or local model is included yet. Make one with
`skywatch investigate --brain gemini --record tests/fixtures/transcripts/<name>.json` (synthetic scenario only:
a recording of a real case contains sensor positions).
