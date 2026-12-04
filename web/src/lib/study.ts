// The 2026 study model as the build-time script summarised it from data/results: synthetic
// runs only (scripts/build-data.mjs refuses any other run id), overall rows and aggregates.
import { readFileSync } from "node:fs";
import { join } from "node:path";

export type StudyModel = "logit_enet" | "lightgbm" | "stepwise_aic";
export type FeatureSet = "facebook" | "survey" | "all";

export interface StudyRun {
  id: string;
  model: StudyModel;
  featureSet: FeatureSet;
  auc: { mean: number; p025: number; p975: number };
  balancedAccuracy: number;
  brierSkill: number;
  calibrationSlope: number;
  calibrationIntercept: number;
  alwaysF: number;
  n: number;
  nM: number;
  permutation: { p: number; count: number } | null;
}

export interface Study {
  profile: string;
  repetitions: number;
  outer: number;
  inner: number;
  /** step()'s candidate cap in the stepwise nested-CV runs (their grid), null when uncapped. */
  maxColumns: number | null;
  runs: StudyRun[];
  stability: {
    id: string;
    /** step()'s candidate cap in the stability run, null when uncapped. */
    maxColumns: number | null;
    bootstraps: number;
    sizeMedian: number;
    fullTerms: number;
    candidates: number;
    reproduced: number;
    top: { key: string; freq: number }[];
  };
}

export const MODELS: StudyModel[] = ["logit_enet", "lightgbm", "stepwise_aic"];
export const SETS: FeatureSet[] = ["facebook", "survey", "all"];

export function readStudy(): Study {
  const study = JSON.parse(readFileSync(join(process.cwd(), "public", "data", "results", "study.json"), "utf-8")) as Study;
  const ids = [...study.runs.map((r) => r.id), study.stability.id];
  if (!ids.every((id) => id.includes("-synthetic-"))) throw new Error("the model page only ever renders synthetic results");
  return study;
}

/** Permutations that reached the observed ROC-AUC, from p = (k + 1) / (B + 1). */
export function reached(p: number, count: number): number {
  const k = Math.round(p * (count + 1)) - 1;
  if (Math.abs((k + 1) / (count + 1) - p) > 1e-9 || k < 0) throw new Error(`permutation p ${p} is not (k + 1) / (${count} + 1)`);
  return k;
}
