// A small, honest demo classifier for the landing story, fitted at build time on the SYNTHETIC deck.
// Logistic regression (L2) on standardized features, scored with 5-fold cross-validation so every
// card is predicted by a model that never saw it. Not a study result: the study's own models (part 2)
// are summarised in components/model/ModelStudy.astro.
import { readSynthetic } from "./density";

export const DEMO_FEATURES = [
  "msg_contacts_female_share",
  "msg_count",
  "msg_chars_mean",
  "msg_n_contacts",
  "msg_top1_share",
  "friends_accepted",
  "big5_agreeableness",
  "big5_extraversion",
] as const;

export interface DemoClassification {
  /** Predicted label per participant, aligned with participants.json. */
  pred: ("F" | "M")[];
  truth: string[];
  accuracy: number;
  /** Share of cards a "always say the majority label" rule gets right. */
  baseline: number;
  /** Share of M-labelled cards the model finds. */
  recallM: number;
  features: number;
  folds: number;
}

/** Everything the model page needs to redraw the demo classifier in the browser. */
export interface DemoModel extends DemoClassification {
  keys: string[];
  /** Standardized feature values per card (missing values imputed with the column mean). */
  x: number[][];
  /** Which fold held each card out. */
  fold: number[];
  /** Per fold: one weight per feature, then the intercept. */
  weights: number[][];
  /** Out-of-fold P(M) per card: each card is scored by the one model that never saw it. */
  prob: number[];
}

const FOLDS = 5;
const LAMBDA = 0.5;
const STEPS = 1500;
const RATE = 0.2;

function fit(x: number[][], y: number[]): number[] {
  const d = x[0].length;
  const w = new Array(d + 1).fill(0) as number[];
  const n = x.length;
  // Weight the minority label up, so the model cannot win by always saying the majority label.
  const pos = y.reduce((a, b) => a + b, 0);
  const wPos = n / (2 * pos), wNeg = n / (2 * (n - pos));
  for (let step = 0; step < STEPS; step++) {
    const g = new Array(d + 1).fill(0) as number[];
    for (let i = 0; i < n; i++) {
      let z = w[d];
      for (let j = 0; j < d; j++) z += w[j] * x[i][j];
      const err = (1 / (1 + Math.exp(-z)) - y[i]) * (y[i] ? wPos : wNeg);
      for (let j = 0; j < d; j++) g[j] += err * x[i][j];
      g[d] += err;
    }
    for (let j = 0; j < d; j++) w[j] -= RATE * (g[j] / n + LAMBDA * w[j] / n);
    w[d] -= RATE * (g[d] / n);
  }
  return w;
}

export function classifyDeck(): DemoClassification {
  const { pred, truth, accuracy, baseline, recallM, features, folds } = demoModel();
  return { pred, truth, accuracy, baseline, recallM, features, folds };
}

export function demoModel(): DemoModel {
  const cols = DEMO_FEATURES.map((k) => readSynthetic(k));
  const people = cols[0].people;
  const truth = people.map((p) => p.gender);
  // Impute missing values with the column mean, then standardize.
  const x = people.map((_, i) => cols.map((c) => c.values[i]));
  for (let j = 0; j < DEMO_FEATURES.length; j++) {
    const seen = x.map((r) => r[j]).filter((v): v is number => v !== null);
    const mean = seen.reduce((a, b) => a + b, 0) / seen.length;
    const sd = Math.sqrt(seen.reduce((a, b) => a + (b - mean) ** 2, 0) / seen.length) || 1;
    x.forEach((r) => (r[j] = ((r[j] ?? mean) - mean) / sd));
  }
  const xs = x as number[][];
  const y = truth.map((g) => (g === "M" ? 1 : 0));
  const pred: ("F" | "M")[] = new Array(people.length);
  const prob: number[] = new Array(people.length);
  const weights: number[][] = [];
  for (let f = 0; f < FOLDS; f++) {
    const train = xs.map((_, i) => i).filter((i) => i % FOLDS !== f);
    const w = fit(train.map((i) => xs[i]), train.map((i) => y[i]));
    weights.push(w);
    xs.forEach((r, i) => {
      if (i % FOLDS !== f) return;
      const z = r.reduce((a, v, j) => a + v * w[j], w[r.length]);
      pred[i] = z > 0 ? "M" : "F";
      prob[i] = 1 / (1 + Math.exp(-z));
    });
  }
  const right = pred.filter((p, i) => p === truth[i]).length;
  const nM = truth.filter((g) => g === "M").length;
  return {
    pred,
    truth,
    accuracy: right / truth.length,
    baseline: Math.max(nM, truth.length - nM) / truth.length,
    recallM: pred.filter((p, i) => p === "M" && truth[i] === "M").length / nM,
    features: DEMO_FEATURES.length,
    folds: FOLDS,
    keys: [...DEMO_FEATURES],
    x: xs,
    fold: xs.map((_, i) => i % FOLDS),
    weights,
    prob,
  };
}
