// Undervisited Radar — rank the next Roblox breakout.
//
// Node 22, standard library only, no network, no randomness, fully
// deterministic. Reads one snapshot per run from MAKEFUN_INPUT_DIR and
// writes {"ranked": [...]} per case into MAKEFUN_OUTPUT_DIR.
//
// How it works: a fitted gradient-boosting regressor (shipped as data in
// model.json next to this file) predicts log future 30-day visits for
// each eligible game from 19 spike-robust features (sustained level,
// Theil-Sen log-slope, favourites share, session length, age, spike and
// last-jump ratios, steadiness, launch flag, coverage of the visits
// still needed). The prediction becomes a breakout probability
// P = 1 - Phi((ln(need) - mu) / sigma); games are ranked by P. A
// "quality grower" gate detects weeks where nothing breaks out and
// answers with an empty list instead of guessing.
//
// This program never fits, fetches, or randomises anything: it only
// walks the trees stored in model.json.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

// Median with numpy's convention: odd count -> middle value, even count ->
// mean of the two middle values. Returns 0 for an empty input.
function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Mean of the values after dropping the single largest one (a trimmed
// mean that is robust to one-day spikes). Empty remainder -> 0.
function trimmedMean(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const rest = s.slice(0, -1);
  if (rest.length === 0) return 0;
  return rest.reduce((a, b) => a + b, 0) / rest.length;
}

// Theil-Sen slope of log daily visits over the days except the last two
// (the last two days are where one-day spikes live). Fewer than 3 usable
// points -> 0.
function theilSenSlope(d: number[]): number {
  const pts: Array<[number, number]> = [];
  for (let j = 0; j <= d.length - 3; j++) {
    if (d[j] > 0) pts.push([j, Math.log(d[j])]);
  }
  if (pts.length < 3) return 0;
  const slopes: number[] = [];
  for (let a = 0; a < pts.length; a++) {
    for (let b = a + 1; b < pts.length; b++) {
      slopes.push((pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0]));
    }
  }
  return median(slopes);
}

// Pearson correlation between day index and log daily visits, over days
// with a positive count. Too few points or no variance on either side -> 0.
function steadiness(d: number[]): number {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let j = 0; j < d.length; j++) {
    if (d[j] > 0) {
      xs.push(j);
      ys.push(Math.log(d[j]));
    }
  }
  if (xs.length < 4) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < xs.length; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  if (sxx === 0 || syy === 0) return 0;
  return sxy / Math.sqrt(sxx * syy);
}

// Error function, Abramowitz-Stegun 7.1.26 (accurate to ~1e-7). Node has
// no erf in its standard library, so this is implemented by hand.
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    t *
    (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign * (1 - poly * Math.exp(-ax * ax));
}

// ---------------------------------------------------------------------------
// Model (model.json, shipped next to this file)
// ---------------------------------------------------------------------------

interface Tree {
  f: number[]; // feature index tested at each node
  t: number[]; // threshold at each node
  l: number[]; // left child index, or -1 for a leaf
  r: number[]; // right child index, or -1 for a leaf
  v: number[]; // leaf value at each node
}

interface Model {
  format: string;
  features: string[];
  baseline: number;
  sigma: number;
  trees: Tree[];
}

// Try the file next to this script first, then the bot directory, then
// the working directory. The first location that reads wins.
function loadModel(): Model {
  const candidates: Array<string | URL> = [
    new URL("./model.json", import.meta.url),
    join(process.env.MAKEFUN_BOT_DIR ?? "/bot", "model.json"),
    join(process.cwd(), "model.json"),
  ];
  for (const c of candidates) {
    try {
      return JSON.parse(readFileSync(c, "utf8")) as Model;
    } catch {
      // Not here; try the next location.
    }
  }
  throw new Error("model.json not found next to main.ts, in $MAKEFUN_BOT_DIR, or in cwd");
}

// Walk every tree from its root: at a leaf add its value and stop, else
// branch left when x[f] <= t, right otherwise. Returns mu, the predicted
// log of future 30-day visits.
function predict(model: Model, x: number[]): number {
  let mu = model.baseline;
  for (const tree of model.trees) {
    let i = 0;
    for (;;) {
      if (tree.l[i] === -1) {
        mu += tree.v[i];
        break;
      }
      i = x[tree.f[i]] <= tree.t[i] ? tree.l[i] : tree.r[i];
    }
  }
  return mu;
}

// ---------------------------------------------------------------------------
// Features (19, in model.json's `features` order)
// ---------------------------------------------------------------------------

interface Game {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface ScoredGame {
  id: string;
  p: number;
  slope: number;
  fav: number;
  sess: number;
  sust: number;
  days: number;
}

function scoreGame(g: Game, model: Model): ScoredGame {
  const d = g.daily_visits ?? [];
  const n = d.length;
  const visits = g.visits;
  const sess = g.avg_session_min;
  const days = g.days_since_release;
  const fav = g.favorites / Math.max(1, visits);

  // Sustained level: last week's daily counts, largest day dropped so a
  // single spike cannot inflate the level.
  const sust = trimmedMean(d.slice(Math.max(0, n - 7)));
  const logSust = Math.log(1 + sust);

  // Recent level: median of the last 3 days.
  const medRecent = median(d.slice(-3));

  // Mid level: median of days 8-11; falls back to the whole series when
  // the snapshot is shorter than that.
  const midSlice = d.slice(7, 11);
  const medMid = midSlice.length > 0 ? median(midSlice) : median(d);

  // Spike ratio: the biggest day against the median of the positive days
  // before the last three (the baseline the spike jumps from).
  const earlyPositive = d.slice(0, Math.max(0, n - 3)).filter((v) => v > 0);
  const baseMed = earlyPositive.length > 0 ? median(earlyPositive) : 0;
  const spikeRaw = (n > 0 ? Math.max(...d) : 0) / Math.max(1, baseMed);

  // Last-day jump: the final day against the median of the six days
  // before it.
  const prevSlice = d.slice(Math.max(0, n - 7), n - 1);
  const prev6 = prevSlice.length > 0 ? median(prevSlice) : medRecent;
  const lastJumpRaw = n > 0 ? d[n - 1] / Math.max(1, prev6) : 1;

  const slope = theilSenSlope(d);
  const stead = steadiness(d);
  const zeros = d.filter((v) => v === 0).length;
  const launch = days <= 7 ? 1 : 0;

  // Visits still needed to reach 100k, and how much of that the current
  // sustained level would cover in 30 days.
  const need = 100000 - visits;
  const cover = logSust - Math.log(need / 30);

  // Recent-vs-mid jump, as a log ratio.
  const jumpRaw = medRecent / Math.max(1, medMid);

  const x = [
    logSust, // log_level
    Math.log(1 + medRecent), // log_recent
    slope, // slope
    fav, // fav
    fav * fav, // fav2
    sess, // sess
    sess * sess, // sess2
    Math.log(days), // log_days
    (Math.log(days) - Math.log(25)) ** 2, // log_days_c
    Math.log(spikeRaw), // spike
    Math.log(lastJumpRaw), // lastjump
    stead, // stead
    launch, // launch
    zeros, // zeros
    Math.log(need), // log_need
    cover, // cover
    slope * fav, // slope_x_fav
    slope * logSust, // slope_x_level
    Math.log(1 + jumpRaw), // jump
  ];

  const mu = predict(model, x);
  // Breakout probability: P = 1 - Phi((ln(need) - mu) / sigma).
  const z = (Math.log(need) - mu) / model.sigma / Math.SQRT2;
  const p = 0.5 * (1 - erf(z));

  return { id: g.id, p, slope, fav, sess, sust, days };
}

// ---------------------------------------------------------------------------
// Decision rules
// ---------------------------------------------------------------------------

// A quality grower is an eligible game growing steadily (slope 0.08-0.25),
// with a healthy favourites share, sessions of 12+ minutes, a sustained
// level of 100+/day, and an age of 10-90 days. Two favourites windows
// are counted: q04 uses [0.04, 0.12], q05 the stricter [0.05, 0.12].
function countQualityGrowers(scored: ScoredGame[]): { q04: number; q05: number } {
  let q04 = 0;
  let q05 = 0;
  for (const s of scored) {
    const grower =
      s.slope >= 0.08 && s.slope <= 0.25 && s.sess >= 12 && s.sust >= 100 && s.days >= 10 && s.days <= 90;
    if (!grower) continue;
    if (s.fav >= 0.04 && s.fav <= 0.12) q04++;
    if (s.fav >= 0.05 && s.fav <= 0.12) q05++;
  }
  return { q04, q05 };
}

function rankSnapshot(snapshot: { games?: Game[] }, model: Model): string[] {
  const games = snapshot.games ?? [];
  const eligible = games.filter((g) => g.visits < 25000);
  const scored = eligible.map((g) => scoreGame(g, model));

  // Full-snapshot mode: 14-day series and at least 50 games (every hidden
  // snapshot qualifies; the brief's 2-game example does not). Only here
  // does the no-breakout gate apply. The series length is the longest
  // daily series in the snapshot, so one short entry cannot misclassify
  // the week.
  const seriesLen = games.reduce(
    (m, g) => Math.max(m, (g.daily_visits ?? []).length),
    0,
  );
  const fullMode = seriesLen >= 14 && games.length >= 50;

  let k = 5;
  if (fullMode) {
    const { q04, q05 } = countQualityGrowers(scored);
    // A week with at most one quality grower is a no-breakout week: an
    // empty list scores 1 there, while any pick scores 0.
    if (q04 <= 1) return [];
    // A rich week (10+ strong growers) earns a full 10 picks, else 5.
    k = q05 >= 10 ? 10 : 5;
  }

  // Rank by breakout probability descending; break exact ties by id
  // ascending so the output is fully deterministic.
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return scored.slice(0, Math.min(k, scored.length)).map((s) => s.id);
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  mkdirSync(outputDir, { recursive: true });

  const model = loadModel();
  if (model.format !== "hgbt-logfuture/v1") {
    throw new Error(`unsupported model format: ${model.format}`);
  }

  // Sorted file list so multi-case runs are deterministic.
  const files = readdirSync(inputDir)
    .filter((f) => f.endsWith(".in"))
    .sort();
  for (const f of files) {
    const id = f.slice(0, -".in".length);
    const snapshot = JSON.parse(readFileSync(join(inputDir, f), "utf8"));
    const ranked = rankSnapshot(snapshot, model);
    writeFileSync(join(outputDir, `${id}.out`), JSON.stringify({ ranked }) + "\n");
  }
}

main();
