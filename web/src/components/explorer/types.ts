export interface Feature {
  key: string;
  family: string;
  unit: string;
  label: string;
}

export interface ExplorerStrings {
  sortBy: string;
  against: string;
  splitBy: string;
  none: string;
  count: string;
  loading: string;
  loadError: string;
  /** "{n}" is replaced by the number of cards with a missing value. */
  rejected: string;
  summary: string;
  facets: Record<"wave" | "gender" | "relationship", string>;
}
