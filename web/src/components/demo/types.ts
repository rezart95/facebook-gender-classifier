export interface TraceMessage {
  thread: number;
  group: boolean;
  sender: string;
  sent_at: string | null;
  text: string;
}

export interface FeatureInfo {
  key: string;
  label: string;
  unit: string;
}

export interface DemoData {
  label: string;
  page: string;
  snippet: string;
  total: number;
  messages: TraceMessage[];
  owner: string;
  ownerMessages: number;
  othersMessages: number;
  groupThreads: number;
  personalThreads: number;
  hits: { feature: string; count: number }[];
  features: FeatureInfo[];
  values: Record<string, number>;
  k: number;
  participant: Record<string, string | number | boolean>;
  anonymized: Record<string, number>;
}

export interface DemoStrings {
  stages: { title: string; body: string }[];
  controls: { prev: string; next: string; play: string; pause: string; restart: string; stage: string };
  fake: string;
  axisDate: string;
  axisHour: string;
  sender: string;
  owner: string;
  others: string;
  hitsTitle: string;
  rowTitle: string;
  anonTitle: string;
  kNote: string;
  /** Label of the shaded 00:00–06:00 band on the message plot. */
  night: string;
  /** "… {n} more messages", under the rendered export page. */
  more: string;
  /** Tag on a count the anonymizer rounds to the nearest ten. */
  rounded: string;
  /** Accessible name of the code panel. */
  printout: string;
}
