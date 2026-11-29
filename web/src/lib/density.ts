import { readFileSync } from "node:fs";
import { join } from "node:path";

const DATA = join(process.cwd(), "public", "data", "synthetic");

export interface Participant {
  pid: string;
  wave: number;
  gender: string;
  relationship: string;
  messages: boolean;
  survey: boolean;
}

export function readSynthetic(key: string): { people: Participant[]; values: (number | null)[] } {
  const people = JSON.parse(readFileSync(join(DATA, "participants.json"), "utf-8")) as Participant[];
  const values = JSON.parse(readFileSync(join(DATA, "features", `${key}.json`), "utf-8")) as (number | null)[];
  return { people, values };
}

/** Gaussian kernel density on [lo, hi] with Silverman's rule, as R's density(bw = "nrd0"). */
export function kde(sample: number[], lo: number, hi: number, n = 96): [number, number][] {
  const m = sample.length;
  const mean = sample.reduce((a, b) => a + b, 0) / m;
  const sd = Math.sqrt(sample.reduce((a, b) => a + (b - mean) ** 2, 0) / (m - 1));
  const sorted = [...sample].sort((a, b) => a - b);
  const q = (p: number) => sorted[Math.floor(p * (m - 1))];
  const iqr = q(0.75) - q(0.25);
  const bw = 0.9 * Math.min(sd, iqr / 1.34 || sd) * m ** -0.2;
  const out: [number, number][] = [];
  for (let i = 0; i < n; i++) {
    const x = lo + ((hi - lo) * i) / (n - 1);
    let sum = 0;
    for (const v of sample) sum += Math.exp(-0.5 * ((x - v) / bw) ** 2);
    out.push([x, sum / (m * bw * Math.sqrt(2 * Math.PI))]);
  }
  return out;
}
