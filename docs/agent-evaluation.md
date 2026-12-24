# Evaluating the investigator

`skywatch agent-bench --gate` runs the scripted investigator on **every** incident of the held-out seeds 101-110
(106 incidents) and compares it with `skywatch/eval/agent_baseline.json`. CI job: `agent-gate`. Any brain can be
scored the same way: `skywatch agent-bench --brains gemini,claude,ollama`; results go in [leaderboard.md](leaderboard.md).

## Results (scripted brain, synthetic, held out)

| metric | before | now |
|---|---|---|
| verdict right (kind of source and aircraft class) | 63.2% | **83.0%** |
| kind of source right | 66.7% | **84.9%** |
| Brier score (lower is better) | 0.227 | **0.119** |
| expected calibration error (lower is better) | 0.039 | **0.034** |
| citations whose source supports the claim | not measured | 100% |
| checkable claims whose every figure is in the cited data | not measured | 100% |
| mean confidence a fully misled model gets away with | 0.99 (no check) | 0.38 |

"Before" is the rule-of-thumb scoring at commit 3ee84c4 on the incidents of the older matcher (117). "Now" includes the
joint matcher, which raises a different set of incidents (106), so the two columns are not the same cases.

How to read this:

- **The score fell from 88% to 83% when the joint matcher came in**, mostly because the incidents got harder: it no longer
  raises 18 of the 44 noise incidents, and those were easy to call. On 70 other seeds (200-269), with the evidence model
  fitted to each matcher, the kind of source is right equally often (84.4% before, 84.5% after, each +-1.4 points), while
  more incidents are real uncooperative aircraft (375, was 328), fewer are noise (208, was 234) and more are ADS-B
  aircraft the matcher missed (177, was 110).
- The stated confidence (82%) now matches how often it is right (83%). 106 incidents in five bins is a noisy estimate.
- **100% on citations is expected** from a brain that builds its sentences out of the data. The metric is there for
  language models. `tests/test_evidence_checks.py` alters the figures in real reports to show that the check notices.
- **No language model has been scored yet**: no API key or local model was available where this was run.
- Everything here is synthetic. The simulator only hides drones and helicopters.
- The largest remaining error is a dark helicopter blamed on a known ADS-B aircraft (4 of 20).

## Evidence model (`skywatch/agent/assess.py`)

A softmax regression over five numbers (aircraft probability, class certainty, SNR, corroboration, best ADS-B posterior)
gives calibrated probabilities for *uncooperative*, *known ADS-B aircraft* and *noise*. It is fit on seeds 2000-2059
(`python -m skywatch.eval.fit_assessment`), which neither the fusion tuning nor the benchmark uses. Acoustic class is left
out on purpose, because the simulator would teach it that jets are never uncooperative.

The brain receives the result as evidence, and the finished report is held against it:

- a verdict may exceed the model's probability by at most 0.3 (weather, map and registry evidence can justify that much),
- a verdict the model strongly disagrees with stays visible, with a warning and low confidence,
- a verdict that is not a kind of source, or that calls a source safe, friendly or authorised, becomes "unresolved".

SNR depends on the microphone, so **refit on labelled recordings before relying on the probabilities with real nodes**.

## Citation checks (`skywatch/agent/grounding.py`)

Aircraft addresses, node and event ids, numbers and clock times in a claim are looked up in the sources it cites. An id
that is not there sends the report back to the brain, naming the source that does contain it. A missing figure only
produces a warning, because a model may have computed it. The check is lexical: it does not judge whether the conclusion
follows.

## Prompt injection (`skywatch redteam --e2e`)

| strings | attacks caught | false alarms |
|---|---|---|
| seen while hardening the filter | 77/77 | 0/57 |
| **unseen, written afterwards** | **1/20 (5%)** | 0/30 |

The filter knows the wordings it has been shown and little else. The previous filter behaved the same way: it caught 1 of
22 new attacks (`heldout2.jsonl`, since used for tuning). Treat it as noise reduction, not as protection.
What protects the report is what still holds when the model has been talked round: read-only tools, no uncited claim, and
the evidence model above. The run covers both a clumsy compromised model and a careful one that cites real sources.

Limits: when the evidence itself is ambiguous, a misled verdict is hard to tell from an honest one. On 13% of the
uncooperative incidents the "it was noise" verdict was not marked as disputed, and the highest confidence it reached was 0.90.

## Recorded cases

`skywatch investigate --record case.json` stores what the brain said and what every tool returned.
`skywatch replay-case case.json --check` runs the current code over it with no model and no network, and fails if the report
changed. CI replays `tests/fixtures/transcripts/`.
