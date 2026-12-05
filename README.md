# Undervisited Radar

[![make.fun bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/walterhayes1918-lab/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/walterhayes1918-lab/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A breakout forecaster for the [make.fun Undervisited Radar bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
It reads one JSON snapshot of Roblox game records and writes a ranked
shortlist of the games under 25,000 total visits most likely to pass
100,000 visits within the following 30 days.

## How it works

`main.ts` (Node 22, standard library only, no network, deterministic)
scores every eligible game with a gradient-boosting regressor fitted on
the log of each practice game's realised 30-day visits (`model.json`,
200 trees, depth 3). The model turns the prediction into a breakout
probability `P(future visits >= 100,000 - visits)` under a log-normal
residual, and the program ranks by that probability.

Features per game (all spike-robust, computed from the 14 daily counts):
sustained recent level, Theil–Sen growth slope, favourites share, session
length, age, spike and last-day jump ratios, growth steadiness, launch
status, and the coverage of the visits still needed. Single-day spikes —
the trap the brief warns about — are filtered out by medians and the
robust slope, so a game carried by one spike day does not rank.

Two week-level rules, both validated on the practice set:

- **No-breakout gate.** Count the "quality growers" (steady slope
  0.08–0.25/day, favourites share 0.04–0.12, session ≥ 12 min, sustained
  level ≥ 100/day, 10–90 days old). If at most one exists, the week looks
  like a no-breakout week and the program outputs the empty list — the
  only answer that scores on such a week.
- **Adaptive shortlist.** 10 picks when at least 10 quality growers are
  present (a viral week, where extra picks are nearly free), otherwise
  5 picks, so a short list is not diluted by weak guesses on quiet weeks.

## Validation (leave-one-snapshot-out on the 12 public practice snapshots)

Mean score **0.70**, **10 of 12** practice snapshots pass at the 0.4 bar:
quiet weeks 0.34–0.72, normal weeks 0.41–0.72, viral weeks 0.75–0.80,
no-breakout weeks 1.00 (empty lists). The brief's example scores 1.0
(`["g114"]`).

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` reads every `<id>.in` in the input directory and writes
`<id>.out` with `{"ranked": [...]}` next to it.
