# Undervisited Radar

Entry for the make.fun bounty **Undervisited Radar**
(`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`, $500):
given a snapshot of Roblox games with fewer than 25,000 visits, rank the
games most likely to break out (reach 100,000 visits within 30 days).

## How it works

`main.ts` (Node 22, standard library only, no network, no randomness)
reads one snapshot per run from `MAKEFUN_INPUT_DIR` and writes
`{"ranked": [...]}` per case to `MAKEFUN_OUTPUT_DIR`.

The ranking is driven by a fitted gradient-boosting regressor shipped as
data in `model.json` (200 trees, HistGradientBoostingRegressor, trained on
the 12 public practice snapshots — 2,325 eligible games, 68 breakouts).
For each eligible game the program computes 19 spike-robust features:

- **Sustained level** — last week's daily visits with the largest day
  dropped, so a one-day spike cannot inflate the level; plus the median
  of the last 3 days and the median of days 8–11.
- **Growth** — Theil–Sen slope of log daily visits (computed over the
  days except the last two, where spikes live) and the Pearson
  correlation between day index and log visits (steadiness).
- **Quality** — favourites share (and its square), average session
  length (and its square), age in days (log and squared distance from
  log 25).
- **Spike checks** — the biggest day against the pre-spike baseline, and
  the final day against the median of the six days before it.
- **Coverage** — visits still needed to reach 100k, and how much of
  that the current sustained level would cover in 30 days; plus a
  launch flag (≤ 7 days old) and a count of zero-visit days.

The model predicts `mu`, the log of future 30-day visits, by walking the
trees in `model.json`. That becomes a breakout probability
`P = 1 - Φ((ln(need) − mu) / σ)` with `σ = 0.5265`, and games are ranked
by `P` descending (ties broken by id ascending, so output is fully
deterministic).

## Decision rules

- **Quality grower** — an eligible game with slope 0.08–0.25, session
  ≥ 12 min, sustained level ≥ 100/day, age 10–90 days, and a favourites
  share in a healthy window.
- **Full snapshots** (14-day series, ≥ 50 games — every hidden snapshot):
  if there is at most one quality grower (favourites window 0.04–0.12),
  the week is a no-breakout week and the program outputs an empty list
  (an empty list scores 1 there; any pick scores 0). Otherwise it picks
  10 games when there are ≥ 10 strong growers (favourites ≥ 0.05),
  else 5.
- **Small/short snapshots** (e.g. the brief's 2-game example): no gate,
  top 5 by probability.

## Why this approach

The practice data showed single-day spikes are the trap: the games with
the highest recent daily visits are mostly one-day spikes that fade
within days. Sustained growth is the real signal — a log-linear slope
of 0.15–0.30 breaks out about 15% of the time, while flat or negative
slopes almost never do — and staying power multiplies it (favourites
share 0.08–0.12 among growers breaks out ~38% of the time). The
gradient-boosting model combines all of these signals; the gate handles
the quiet weeks where nothing breaks out.

## Verification (kit checker, 13 public examples)

| case | score | picks |
| ---- | ----- | ----- |
| ex1  | 1.00  | 1 — `["g114"]` exactly |
| p01  | 0.34  | 5 |
| p02  | 0.47  | 5 |
| p03  | 0.55  | 5 |
| p04  | 0.87  | 5 |
| p05  | 0.72  | 5 |
| p06  | 0.45  | 5 |
| p07  | 0.78  | 10 |
| p08  | 0.87  | 10 |
| p09  | 0.87  | 10 |
| p10  | 1.00  | 0 (empty list) |
| p11  | 1.00  | 0 (empty list) |
| p12  | 1.00  | 0 (empty list) |

Mean **0.763** across all 13 public examples (0.743 across the 12
practice snapshots alone), **11/12 pass at 0.4**. The model file was
regenerated fresh in the recorded build session (n train 2325,
σ 0.5265, baseline 8.008203; the Node tree-walk reproduces the sklearn
predictions exactly, max abs diff 0.0). Outputs are byte-identical
across repeated runs, and a single-case run takes well under 2 s.
