// The 2019 model exactly as published: thesis §3.3 (Fig. 3.1) for the fitted terms, §3.4
// (Figs 3.2 and 3.3) for the two confusion tables. P(M) is coded 1. Nothing here is recomputed.
export interface Term {
  key: string;
  est: number;
  se: number;
  /** z value as printed in the thesis table. */
  z: number;
  p: string;
  /** Decimals the thesis printed for the estimate and its standard error. */
  digits: number;
}

export const TERMS: Term[] = [
  { key: "(Intercept)", est: 3.7102, se: 1.0806, z: 3.43, p: "0.0006", digits: 4 },
  { key: "msg_MFprops.femmine", est: -11.9588, se: 2.305, z: -5.19, p: "<0.0001", digits: 4 },
  { key: "msg_freq_ore.04", est: -1633.5915, se: 481.6668, z: -3.39, p: "0.0007", digits: 4 },
  { key: "others_personal.oppresso", est: 13.9611, se: 4.3421, z: 3.22, p: "0.0013", digits: 4 },
  { key: "others_grp.conto", est: 2.8414, se: 0.851, z: 3.34, p: "0.0008", digits: 4 },
  { key: "wall_freq_ore.00", est: 18.9403, se: 6.7674, z: 2.8, p: "0.0051", digits: 4 },
  { key: "wall_freq_giorni.domenic", est: 6.1567, se: 2.0611, z: 2.99, p: "0.0028", digits: 4 },
  { key: "wall_azioni.w_nuovaFoto", est: -0.0046, se: 0.0027, z: -1.7, p: "0.0901", digits: 4 },
  { key: "others_grp.senti", est: -0.702, se: 0.2467, z: -2.85, p: "0.0044", digits: 4 },
];

export type Threshold = "0.5" | "0.42";
export const THRESHOLDS: Threshold[] = ["0.5", "0.42"];

/** Rows are the label on the profile, columns what the model called it. */
export const TEST = { F: 49, M: 13 } as const;
export const MATRIX: Record<Threshold, { ff: number; fm: number; mf: number; mm: number }> = {
  "0.5": { ff: 44, fm: 5, mf: 10, mm: 3 },
  "0.42": { ff: 44, fm: 5, mf: 7, mm: 6 },
};
