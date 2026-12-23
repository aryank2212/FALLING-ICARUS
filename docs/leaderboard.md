# Brain leaderboard (synthetic incidents)

Same incidents for every brain: the top incidents of synthetic seeds [101, 102, 103, 104, 105], offline tools. Truth comes from the
simulator. Synthetic incidents are easier than real ones and the scripted brain was written by the same
author as the simulator, so read this as a regression and comparison harness, not a capability claim.

| brain | incidents | accuracy | when answered | unresolved | Brier | claims | tools | bounced | median latency s | est. tokens | est. cost $/report |
|---|---|---|---|---|---|---|---|---|---|---|---|
| scripted | 20 | 0.65 | 0.65 | 0.00 | 0.214 | 8.0 | 8 | 0.00 | 0.054 | 43744 | 0.0 |
| gemini | skipped: GEMINI_API_KEY is not set (put it in .env, never in code) | | | | | | | | | | |
| ollama:unanswered | skipped: brain never answered (not running or not reachable?) | | | | | | | | | | |

Confusion (truth -> report):

- **scripted**: adsb->helicopter 1, adsb->other 1, drone->drone 6, helicopter->helicopter 7, helicopter->other 1, noise->drone 2, noise->other 2
