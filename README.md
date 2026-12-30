# Rail Loom

**53.7 on the five public practice cities.** Lower scores use less track. All five networks passed the coverage, detour and resilience tests in the [official challenge kit](https://github.com/LordSecretive/beat-the-slime-mould/tree/867823f0b931eba8429a84e243f0974560872afa).

## How the recipe works

Rail Loom builds a tree through the population peaks, reinforces vulnerable cuts and trades links to reduce detours. It then shares junctions, bends track toward populated cells and shortens feeders while preserving coverage.

**Biggest saving.** Replacing a fixed detour target and straight backbone with density-sensitive service targets, edge exchanges and bent corridors cut the Warsaw network from about 427 km to 355 km in one iteration. Later refinements also let two cells share a stop where their 1 km service discs overlap.

**Where it can fail.** The solver sees no stations. It may spend too much track on peripheral peaks in a city with sparse rail or underestimate the coverage of a dense commuter system. Terrain and construction costs are outside this benchmark.

| Practice city | Track in km | People near | Mean detour | Cut off | Score |
|---|---:|---:|---:|---:|---:|
| Berlin | 335.7 | 68.90% | 1.3962 | 0.00% | 36.4 |
| Madrid | 384.1 | 75.10% | 1.3619 | 1.93% | 54.1 |
| Seoul | 513.1 | 75.04% | 1.3966 | 0.91% | 46.6 |
| Vienna | 324.3 | 70.54% | 1.4238 | 19.10% | 53.3 |
| Warsaw | 329.5 | 59.38% | 1.3892 | 15.94% | 78.2 |

## Reproduce

Run the solver offline with Python, NumPy and SciPy. The only data input is the supplied JSON with `people` and `peaks`. The output contains `nodes`, `links` and `peaks`. Every search uses fixed seeds and iteration counts.

    python entry.py city.json network.json

To score the practice set, use the official kit and point its scorer at this file.

    python score.py --run /path/to/entry.py

Tested locally with CPython 3.13, NumPy 2.4.3, SciPy 1.17.1 and NetworkX 3.6.1, using the kit's separate input export and network scoring modes. A separate CPython 3.12 check verified output geometry, reachability and distances. The final runs in a different environment with unseen cities. Practice results do not predict a final rank.

This is an original challenge entry developed with OpenAI Codex. The challenge's practice data are from WorldPop 2020 (CC BY 4.0) and OpenStreetMap contributors (ODbL). This repository contains the solver and notes only.
