// Build-time data for the website: the synthetic dataset (data/synthetic) split into one small
// JSON array per feature, which the pages read at build time, and the synthetic study results
// (data/results) as one small summary. Synthetic rows and synthetic runs only.
import { copyFile, mkdir, readdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { asyncBufferFromFile, parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";

const web = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const synthetic = resolve(web, "..", "data", "synthetic");
const out = join(web, "public", "data", "synthetic");

const csv = (await readFile(join(synthetic, "participants.csv"), "utf-8")).trim().split("\n");
const header = csv[0].split(",");
const people = csv.slice(1).map((line) => Object.fromEntries(line.split(",").map((v, i) => [header[i], v])));
if (!people.every((p) => /^S\d{3,}$/.test(p.pid))) throw new Error("participants must be synthetic S-IDs");

const file = await asyncBufferFromFile(join(synthetic, "features.parquet"));
const rows = await parquetReadObjects({ file, compressors });
const byPid = new Map(rows.map((row) => [row.pid, row]));
const keys = Object.keys(rows[0]).filter((key) => key !== "pid");

await rm(out, { recursive: true, force: true });
await mkdir(join(out, "features"), { recursive: true });
const participants = people.map((p) => ({
  pid: p.pid,
  wave: Number(p.wave),
  gender: p.gender,
  relationship: p.relationship,
  messages: p.has_messages === "True",
  survey: p.has_survey === "True",
}));
await writeFile(join(out, "participants.json"), JSON.stringify(participants));
for (const key of keys) {
  const values = people.map((p) => {
    const value = byPid.get(p.pid)?.[key];
    return value === null || value === undefined || Number.isNaN(value) ? null : Number(value);
  });
  await writeFile(join(out, "features", `${key}.json`), JSON.stringify(values));
}
await writeFile(join(out, "index.json"), JSON.stringify({ rows: people.length, features: keys }));
console.log(`synthetic data: ${people.length} rows, ${keys.length} features -> public/data/synthetic`);

// The 2019 thesis and one of its aggregate figures, served from docs/thesis (no second copy in git).
const thesis = resolve(web, "..", "docs", "thesis");
const thesisOut = join(web, "public", "thesis");
await mkdir(thesisOut, { recursive: true });
for (const [from, to] of [
  ["tesi-finale-2019.pdf", "tesi-finale-2019.pdf"],
  [join("figures", "densitaconfronto.png"), "densitaconfronto.png"],
  [join("figures", "freqMF.png"), "freqMF.png"],
]) {
  await copyFile(join(thesis, from), join(thesisOut, to));
}
console.log("thesis: PDF and figure -> public/thesis");

// The 2026 study model on the synthetic data: the nine nested-CV runs (three models x three
// feature sets) and the bootstrap-stepwise stability run, read from data/results. Overall rows
// and aggregates only, and only from synthetic run ids: the site never shows a private result.
const results = resolve(web, "..", "data", "results");
const MODELS = ["logit_enet", "lightgbm", "stepwise_aic"];
const SETS = ["facebook", "survey", "all"];
const TOP = 8;
const readRun = async (dir) => {
  const run = JSON.parse(await readFile(join(results, dir, "run.json"), "utf-8"));
  if (!run.run_id.includes("-synthetic-") || run.source !== "synthetic" || run.run_id !== dir) {
    throw new Error(`${dir}: the website reads synthetic results only`);
  }
  return run;
};
const readTable = async (dir, name) => parquetReadObjects({ file: await asyncBufferFromFile(join(results, dir, name)), compressors });
const overall = async (dir) => {
  const rows = await readTable(dir, "metrics.parquet");
  return new Map(rows.filter((r) => r.repeat === null && r.fold === null).map((r) => [r.metric, Number(r.value)]));
};
const need = (metrics, dir, key) => {
  const v = metrics.get(key);
  if (v === undefined || !Number.isFinite(v)) throw new Error(`${dir}: no finite overall ${key}`);
  return v;
};
const dirs = (await readdir(results, { withFileTypes: true })).filter((d) => d.isDirectory()).map((d) => d.name);

const studyRuns = [];
let scheme;
// The candidate cap step() worked under, from the stepwise runs' own grids: they must agree.
const stepCaps = new Set();
for (const dir of dirs.filter((d) => d.startsWith("2026-nested_cv-synthetic-")).sort()) {
  const run = await readRun(dir);
  const { model, feature_set: featureSet, repetitions, outer_folds: outer, inner_folds: inner, profile } = run.params;
  const here = { profile, repetitions, outer, inner };
  if (scheme && JSON.stringify(scheme) !== JSON.stringify(here)) throw new Error(`${dir}: a different CV scheme`);
  scheme = here;
  if (model === "stepwise_aic") {
    const grid = run.params.grid ?? [];
    if (grid.length === 0) throw new Error(`${dir}: a stepwise run with no grid`);
    for (const point of grid) stepCaps.add(point.max_columns ?? null);
  }
  const m = await overall(dir);
  const entry = {
    id: dir,
    model,
    featureSet,
    auc: { mean: need(m, dir, "roc_auc.mean"), p025: need(m, dir, "roc_auc.p025"), p975: need(m, dir, "roc_auc.p975") },
    balancedAccuracy: need(m, dir, "balanced_accuracy.mean"),
    brierSkill: need(m, dir, "brier_skill.mean"),
    calibrationSlope: need(m, dir, "calibration.slope.mean"),
    calibrationIntercept: need(m, dir, "calibration.intercept.mean"),
    alwaysF: need(m, dir, "baseline.always_f_accuracy"),
    n: need(m, dir, "population.n"),
    nM: need(m, dir, "population.n_m"),
    permutation: null,
  };
  if (featureSet === "all" && model !== "stepwise_aic") {
    entry.permutation = { p: need(m, dir, "permutation.roc_auc.p"), count: need(m, dir, "permutation.count") };
  }
  studyRuns.push(entry);
}
for (const model of MODELS) {
  for (const set of SETS) {
    if (studyRuns.filter((r) => r.model === model && r.featureSet === set).length !== 1) {
      throw new Error(`data/results needs exactly one synthetic nested-CV run of ${model} on ${set}`);
    }
  }
}
if (studyRuns.length !== MODELS.length * SETS.length) throw new Error("unexpected nested-CV runs in data/results");
if (stepCaps.size !== 1) throw new Error(`the stepwise nested-CV runs disagree on step()'s candidate cap: ${[...stepCaps].join(", ")}`);
const [maxColumns] = stepCaps;
if (maxColumns !== null && !(Number.isInteger(maxColumns) && maxColumns > 0)) throw new Error(`a bad step() candidate cap: ${maxColumns}`);

const stabilityDirs = dirs.filter((d) => d.startsWith("2026-stability-synthetic-"));
if (stabilityDirs.length !== 1) throw new Error("data/results needs exactly one synthetic stability run");
const stabilityDir = stabilityDirs[0];
const stabilityRun = await readRun(stabilityDir);
const sm = await overall(stabilityDir);
const importance = await readTable(stabilityDir, "importance.parquet");
const top = importance
  .filter((r) => r.measure === "step_freq" && r.value !== null)
  .map((r) => ({ key: String(r.feature_key), freq: Number(r.value) }))
  .sort((a, b) => b.freq - a.freq || a.key.localeCompare(b.key))
  .slice(0, TOP);
const study = {
  ...scheme,
  maxColumns,
  runs: studyRuns,
  stability: {
    id: stabilityDir,
    maxColumns: stabilityRun.params.max_columns ?? null,
    bootstraps: need(sm, stabilityDir, "bootstrap.count"),
    sizeMedian: need(sm, stabilityDir, "size.median"),
    fullTerms: need(sm, stabilityDir, "full.terms"),
    candidates: need(sm, stabilityDir, "full.candidates"),
    reproduced: need(sm, stabilityDir, "reproduces_full_selection"),
    top,
  },
};
const resultsOut = join(web, "public", "data", "results");
await rm(resultsOut, { recursive: true, force: true });
await mkdir(resultsOut, { recursive: true });
await writeFile(join(resultsOut, "study.json"), JSON.stringify(study));
console.log(`study model: ${studyRuns.length} synthetic nested-CV runs and 1 stability run -> public/data/results`);
