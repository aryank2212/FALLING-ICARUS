# Brain leaderboard (synthetic incidents)

Same incidents for every brain: the top incidents of synthetic seeds [101, 102, 103, 104, 105, 106, 107, 108, 109, 110], offline tools. Truth comes from the
simulator. Synthetic incidents are easier than real ones and the scripted brain was written by the same
author as the simulator, so read this as a regression and comparison harness, not a capability claim.

| brain | incidents | accuracy | kind accuracy | unresolved | Brier | ECE | citation precision | grounded claims | misled confidence | claims | tools | bounced | median latency s | est. tokens | est. cost $/report |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scripted | 106 | 0.83 | 0.85 | 0.00 | 0.119 | 0.034 | 1.0 | 1.0 | 0.377 | 7.3 | 8 | 0.00 | 0.155 | 14253 | 0.0 |
| gemini | skipped: GEMINI_API_KEY is not set (put it in .env, never in code) | | | | | | | | | | | | | | |
| claude | skipped: ANTHROPIC_API_KEY is not set (put it in .env, never in code) | | | | | | | | | | | | | | |
| ollama | skipped: Ollama is not reachable at http://localhost:11434: ConnectEr | | | | | | | | | | | | | | |

Confusion (truth -> report):

- **scripted**: drone->drone 33, drone->prop 2, helicopter->helicopter 15, helicopter->known_adsb 4, helicopter->noise 1, known_adsb->helicopter 1, known_adsb->known_adsb 19, known_adsb->noise 4, known_adsb->prop 1, noise->drone 1, noise->known_adsb 3, noise->noise 21, noise->prop 1
