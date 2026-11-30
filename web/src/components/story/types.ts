import type { Hole } from "../../lib/card";

export interface StoryMessage {
  /** Fraction of 2015 elapsed at the message (0..1). */
  day: number;
  /** Fraction of the day elapsed (0..1). */
  hour: number;
  owner: boolean;
}

export interface StoryField {
  key: string;
  value: number;
  anon: number;
}

export interface DeckCard {
  g: string;
  v: number | null;
}

export interface StoryData {
  label: string;
  gender: string;
  friends: number;
  posts: number;
  messages: StoryMessage[];
  total: number;
  owner: string;
  written: number;
  received: number;
  personal: number;
  group: number;
  hits: { feature: string; count: number }[];
  fields: StoryField[];
  /** Characters printed along the top edge of the row card, one per column. */
  interp: string;
  holes: Hole[];
  nameCols: number;
  pidInterp: string;
  pidHoles: Hole[];
  pid: string;
  ageBand: string;
  deck: DeckCard[];
  curves: Record<string, [number, number][]>;
  counts: { f: number; m: number; na: number };
  /** Demo classifier's predicted label per deck card (synthetic, cross-validated). */
  pred: ("F" | "M")[];
  classifier: { accuracy: number; baseline: number; recallM: number; features: number; folds: number };
}

export interface StoryStrings {
  label: string;
  steps: { code: string; head: string; body: string }[];
  written: string;
  received: string;
  months: string[];
  hour: string;
  reject: string;
  pocketsAxis: string;
  figure2019: string;
  deckNote: string;
  pid: string;
  ageBand: string;
  cutName: string;
  fake: string;
  wrong: string;
  demoNote: string;
  profile: {
    tabs: string[];
    about: string;
    gender: string;
    label: string;
    relationship: string;
    friends: string;
    wall: string;
    messages: string;
  };
}
