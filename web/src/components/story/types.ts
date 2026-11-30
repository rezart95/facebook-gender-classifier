import type { Hole } from "../../lib/card";
import type { Strings } from "../../i18n/en";

export interface StoryMessage {
  /** Fraction of 2015 elapsed at the message (0..1). */
  day: number;
  /** Fraction of the day elapsed (0..1). */
  hour: number;
  owner: boolean;
  /** Which chat the message belongs to, and its position in that chat. */
  thread: number;
  k: number;
}

export interface StoryField {
  key: string;
  value: number;
  anon: number;
}

/** One synthetic card. `null` everywhere means the card holds no messages. */
export interface DeckCard {
  id: string;
  g: string;
  /** Share of chat contacts with a female first name. */
  v: number | null;
  /** First quartile, median and third quartile of the card's message lengths, in characters. */
  q1: number | null;
  med: number | null;
  q3: number | null;
  /** Mean message length, the quantity the 2019 thesis tested. */
  mean: number | null;
  /** Messages in the twelve-month window. */
  n: number | null;
}

export interface Quartiles {
  n: number;
  q1: number;
  med: number;
  q3: number;
}

export interface ChatThread {
  name: string;
  initials: string;
  group: boolean;
  n: number;
  last: string;
}

export interface ProfilePost {
  kind: "status" | "photo" | "link";
  date: string;
  likes: number;
  comments: number;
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
  profile: {
    threads: ChatThread[];
    friendInitials: string[];
    livesIn: string;
    from: string;
    born: string;
    photos: number;
    posts: ProfilePost[];
  };
  deck: DeckCard[];
  curves: Record<string, [number, number][]>;
  counts: { f: number; m: number; na: number };
  /** Median share of female-name contacts per label. */
  shareMedian: Record<string, number>;
  /** Quartiles of the cards' median message length, over the whole deck. */
  deckMedians: Quartiles;
  /** Per label: quartiles of mean message length and of messages in twelve months. */
  lengths: Record<string, { chars: Quartiles; volume: Quartiles }>;
  /** Per label: mean share of a card's messages in each of the 24 hours. */
  hours: Record<string, number[]>;
  /** Demo classifier's predicted label per deck card (synthetic, cross-validated). */
  pred: ("F" | "M")[];
  classifier: { accuracy: number; baseline: number; recallM: number; features: number; folds: number };
}

export type StoryStrings = Strings["story"];
