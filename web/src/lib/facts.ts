// Every value the landing plots, with where it comes from. Nothing here is invented:
// 2019 values come from the thesis and its feature table, 2026 values from the remake's reports.
export type Era = "2019" | "2026";
/** ggplot shape semantics: 16 = checked, 1 = reference / as published, 4 = contradicted. */
export type Mark = "checked" | "reference" | "contradicted";
export type AspectId = "window" | "features" | "agreement" | "protection";

export interface Point {
  era: Era;
  value: number;
  mark: Mark;
  label: { en: string; it: string };
}

export interface Aspect {
  id: AspectId;
  max: number;
  ticks: number[];
  points: Point[];
}

export const ASPECTS: Aspect[] = [
  {
    id: "window",
    max: 13,
    ticks: [0, 3, 6, 9, 12],
    points: [
      { era: "2019", value: 6, mark: "contradicted", label: { en: "6 stated", it: "6 dichiarati" } },
      { era: "2019", value: 12, mark: "checked", label: { en: "12 used", it: "12 usati" } },
      { era: "2026", value: 12, mark: "checked", label: { en: "12", it: "12" } },
    ],
  },
  {
    id: "features",
    max: 600,
    ticks: [0, 200, 400, 600],
    points: [
      { era: "2019", value: 530, mark: "reference", label: { en: "530", it: "530" } },
      { era: "2026", value: 577, mark: "checked", label: { en: "577", it: "577" } },
    ],
  },
  {
    id: "agreement",
    max: 100,
    ticks: [0, 25, 50, 75, 100],
    points: [
      { era: "2019", value: 100, mark: "reference", label: { en: "reference", it: "riferimento" } },
      { era: "2026", value: 70.4, mark: "checked", label: { en: "70.4 values", it: "70,4 valori" } },
      { era: "2026", value: 100, mark: "checked", label: { en: "100 labels", it: "100 etichette" } },
    ],
  },
  {
    // Smallest group a participant can hide in: 1 when names are stored, 5 under the k-anonymity rule.
    id: "protection",
    max: 6,
    ticks: [0, 1, 2, 3, 4, 5, 6],
    points: [
      { era: "2019", value: 1, mark: "reference", label: { en: "1 · names stored", it: "1 · nomi salvati" } },
      { era: "2026", value: 5, mark: "checked", label: { en: "5 · pseudonyms", it: "5 · pseudonimi" } },
    ],
  },
];

export const REPO = "https://github.com/rezart95/facebook-gender-classifier";
export const GOLDEN_REPORT = `${REPO}/blob/main/docs/extraction-golden-report.md`;
export const GOLDEN_GAPS = `${REPO}/blob/main/docs/extraction-golden-gaps.md`;
export const SYNTHETIC_README = `${REPO}/blob/main/data/synthetic/README.md`;
export const THESIS_PDF = "/thesis/tesi-finale-2019.pdf";
export const MODEL_CARD = `${REPO}/blob/main/docs/model-card.md`;
export const DATA_CARD = `${REPO}/blob/main/docs/data-card.md`;
export const LIMITATIONS = `${REPO}/blob/main/docs/limitations-and-ethics.md`;
// The tidy R analysis; its README records the R-vs-Python agreement count the model page quotes.
export const R_REFERENCE = `${REPO}/tree/main/r-reference/tidy`;
