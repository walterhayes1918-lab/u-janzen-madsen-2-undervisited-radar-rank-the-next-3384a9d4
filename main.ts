// Undervisited Radar — rank the next Roblox breakout.
// Reads one snapshot per run from MAKEFUN_INPUT_DIR, writes a ranked
// shortlist of game ids (visits < 25,000 only, at most 10) to
// MAKEFUN_OUTPUT_DIR. Node 22+, stdlib only, no network, no randomness.
//
// Ranking: a fitted gradient-boosting model (model.json, shipped next to
// this file) predicts log future 30-day visits; each game's breakout
// probability P is the survival probability of that prediction against
// the 100,000-visit threshold. A snapshot-level gate guards the
// no-breakout weeks: when almost no game looks like a quality grower,
// the honest answer is an empty list.

import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const MAX_PICKS = 10;
const ELIGIBLE_VISITS = 25000;
const BREAKOUT_VISITS = 100000;

// ---------------------------------------------------------------- model --

interface Tree {
  f: number[];
  t: number[];
  l: number[];
  r: number[];
  v: number[];
}

interface Model {
  features: string[];
  baseline: number;
  sigma: number;
  trees: Tree[];
}

function loadModel(): Model {
  const candidates: string[] = [];
  try {
    candidates.push(fileURLToPath(new URL("./model.json", import.meta.url)));
  } catch {
    // fall through to the other locations
  }
  const botDir = process.env.MAKEFUN_BOT_DIR ?? "/bot";
  candidates.push(path.join(botDir, "model.json"));
  candidates.push(path.join(process.cwd(), "model.json"));

  for (const p of candidates) {
    try {
      const raw = fs.readFileSync(p, "utf8");
      const parsed = JSON.parse(raw) as Model;
      if (parsed && Array.isArray(parsed.trees) && Array.isArray(parsed.features)) {
        return parsed;
      }
    } catch {
      // try the next location
    }
  }
  throw new Error("could not load model.json from any known location");
}

// ------------------------------------------------------------- math utils --

// Median, numpy convention: odd count -> middle, even -> mean of two middles.
function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(xs: number[]): number {
  if (xs.length === 0) return 0;
  let sum = 0;
  for (const x of xs) sum += x;
  return sum / xs.length;
}

// erf via the Abramowitz-Stegun 7.1.26 rational approximation (|eps| < 1.5e-7).
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
    t;
  return sign * (1 - poly * Math.exp(-ax * ax));
}

// ----------------------------------------------------------------- features --

interface Game {
  id: string;
  name?: string;
  creator?: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Snapshot {
  snapshot_date: string;
  games: Game[];
}

// The 19 features, in model.json's `features` order, plus the raw scalars
// the snapshot-level gate needs (recomputed nowhere else).
interface FeatureSet {
  x: number[];
  slope: number;
  fav: number;
  sust: number;
}

function featuresFor(g: Game): FeatureSet {
  const d = g.daily_visits;
  const n = d.length;
  const visits = g.visits;
  const favRaw = g.favorites;
  const sess = g.avg_session_min;
  const days = g.days_since_release;

  // Recent level: median of the last 3 daily counts.
  const medRecent = median(d.slice(-3));

  // Mid level: median of days 8-11 (indices 7..10); whole series if absent.
  const midSlice = d.slice(7, 11);
  const medMid = midSlice.length > 0 ? median(midSlice) : median(d);

  // Sustained level: last 7 days, sorted, largest dropped, mean of the rest.
  const last7 = [...d.slice(Math.max(0, n - 7))].sort((a, b) => a - b);
  const sust = last7.length <= 1 ? (last7[0] ?? 0) : mean(last7.slice(0, -1));

  // Spike vs. the pre-recent baseline.
  const early = d.slice(0, Math.max(0, n - 3)).filter((v) => v > 0);
  const baseMed = early.length > 0 ? median(early) : 0;
  const spikeRaw = Math.max(...d, 0) / Math.max(1, baseMed);

  // Jump on the final day vs. the median of the previous 6 days.
  const prevSlice = d.slice(Math.max(0, n - 7), n - 1);
  const prev6 = prevSlice.length > 0 ? median(prevSlice) : medRecent;
  const lastjumpRaw = d[n - 1] / Math.max(1, prev6);

  // Theil-Sen slope of log daily visits over the first n-3 days (spike-robust).
  const pts: [number, number][] = [];
  for (let j = 0; j <= n - 3; j++) {
    if (d[j] > 0) pts.push([j, Math.log(d[j])]);
  }
  let slope = 0;
  if (pts.length >= 3) {
    const slopes: number[] = [];
    for (let a = 0; a < pts.length; a++) {
      for (let b = a + 1; b < pts.length; b++) {
        slopes.push((pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0]));
      }
    }
    slope = median(slopes);
  }

  // Steadiness: Pearson correlation of day index vs. log daily visits.
  let stead = 0;
  const logPts: [number, number][] = [];
  for (let j = 0; j < n; j++) {
    if (d[j] > 0) logPts.push([j, Math.log(d[j])]);
  }
  if (logPts.length >= 4) {
    const mx = mean(logPts.map((p) => p[0]));
    const my = mean(logPts.map((p) => p[1]));
    let sxy = 0;
    let sxx = 0;
    let syy = 0;
    for (const [x, y] of logPts) {
      const dx = x - mx;
      const dy = y - my;
      sxy += dx * dy;
      sxx += dx * dx;
      syy += dy * dy;
    }
    if (sxx > 0 && syy > 0) stead = sxy / Math.sqrt(sxx * syy);
  }

  const zeros = d.filter((v) => v === 0).length;
  const launch = days <= 7 ? 1 : 0;
  const fav = favRaw / Math.max(1, visits);
  const need = BREAKOUT_VISITS - visits; // > 0 for eligible games
  const logSust = Math.log(1 + sust);
  const cover = logSust - Math.log(need / 30);
  const jumpRaw = medRecent / Math.max(1, medMid);
  const logDays = Math.log(days);

  const x = [
    logSust, // log_level
    Math.log(1 + medRecent), // log_recent
    slope, // slope
    fav, // fav
    fav * fav, // fav2
    sess, // sess
    sess * sess, // sess2
    logDays, // log_days
    (logDays - Math.log(25)) ** 2, // log_days_c
    Math.log(spikeRaw), // spike
    Math.log(lastjumpRaw), // lastjump
    stead, // stead
    launch, // launch
    zeros, // zeros
    Math.log(need), // log_need
    cover, // cover
    slope * fav, // slope_x_fav
    slope * logSust, // slope_x_level
    Math.log(1 + jumpRaw), // jump
  ];
  return { x, slope, fav, sust };
}

// Walk one tree from node 0; leaf when l[i] === -1.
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

// Breakout probability: P(future 30-day visits >= 100k) under a
// log-normal with mean mu and the model's sigma.
function breakoutProb(mu: number, need: number, sigma: number): number {
  const z = (Math.log(need) - mu) / sigma / Math.SQRT2;
  return 0.5 * (1 - erf(z));
}

// ------------------------------------------------------------------- ranking --

interface Scored {
  id: string;
  p: number;
  slope: number;
  fav: number;
  sess: number;
  sust: number;
  days: number;
}

function rankSnapshot(model: Model, snap: Snapshot): string[] {
  const eligible = snap.games.filter((g) => g.visits < ELIGIBLE_VISITS);
  if (eligible.length === 0) return [];

  const seriesLen = Math.max(...snap.games.map((g) => g.daily_visits.length));
  const fullMode = seriesLen >= 14 && snap.games.length >= 50;

  const scored: Scored[] = eligible.map((g) => {
    const feats = featuresFor(g);
    const mu = predict(model, feats.x);
    const need = BREAKOUT_VISITS - g.visits;
    const p = breakoutProb(mu, need, model.sigma);
    return {
      id: g.id,
      p,
      slope: feats.slope,
      fav: feats.fav,
      sess: g.avg_session_min,
      sust: feats.sust,
      days: g.days_since_release,
    };
  });

  // A "quality grower": steady growth, healthy favourites, long sessions,
  // a real sustained level, and a mid-age game (not a launch spike, not stale).
  const isGrower = (s: Scored, lo: number, hi: number): boolean =>
    s.slope >= 0.08 &&
    s.slope <= 0.25 &&
    s.fav >= lo &&
    s.fav <= hi &&
    s.sess >= 12 &&
    s.sust >= 100 &&
    s.days >= 10 &&
    s.days <= 90;

  let k = 5;
  if (fullMode) {
    const q04 = scored.filter((s) => isGrower(s, 0.04, 0.12)).length;
    const q05 = scored.filter((s) => isGrower(s, 0.05, 0.12)).length;
    // A week with (almost) no quality grower is a no-breakout week:
    // any pick scores 0, only the empty list scores 1.
    if (q04 <= 1) return [];
    k = q05 >= 10 ? MAX_PICKS : 5;
  }

  // Rank by breakout probability, ties broken by id (deterministic).
  scored.sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return scored.slice(0, Math.min(k, scored.length)).map((s) => s.id);
}

// ---------------------------------------------------------------------- main --

function main(): void {
  const model = loadModel();
  fs.mkdirSync(OUTPUT_DIR, { recursive: true });

  const files = fs
    .readdirSync(INPUT_DIR)
    .filter((f) => f.endsWith(".in"))
    .sort();
  for (const f of files) {
    const id = f.slice(0, -3);
    const snap = JSON.parse(fs.readFileSync(path.join(INPUT_DIR, f), "utf8")) as Snapshot;
    const ranked = rankSnapshot(model, snap);
    fs.writeFileSync(path.join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked }) + "\n", "utf8");
  }
}

main();
