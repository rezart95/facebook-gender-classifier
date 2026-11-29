// The knitr chunk each stage appends to the console: the call, then its "##" output.
import type { DemoData } from "./types";

export interface Chunk {
  call: string;
  output: string[];
}

const pad = (s: string, n: number) => (s.length >= n ? s.slice(0, n - 1) + "…" : s.padEnd(n));
const time = (iso: string | null) => (iso ? iso.slice(0, 16).replace("T", " ") : "NA");

export function chunks(d: DemoData): Chunk[] {
  const snippet = d.snippet.replace(/></g, ">\n<").split("\n").slice(0, 7);
  const rows = d.messages.slice(0, 6).map((m, i) => `${String(i + 1).padStart(2)} ${pad(m.sender, 15)} ${time(m.sent_at)}  ${pad(m.text, 26)}`);
  const hits = [...d.hits].sort((a, b) => b.count - a.count).slice(0, 6);
  const named = d.features.slice(0, 8).map((f) => `${f.key}  ${d.values[f.key]}`);
  const p = d.participant;
  return [
    { call: `raw <- read_page("${d.label}", "${d.page}")`, output: snippet },
    {
      call: "msgs <- parse_messages(raw)",
      output: [`# A tibble: ${d.total} × 4   (first ${d.messages.length} shown)`, "   sender          sent_at           text", ...rows, `# … with ${d.total - 6} more rows`],
    },
    {
      call: "owner <- find_owner(msgs)",
      output: [`[1] "${d.owner}"   # ${d.ownerMessages} written, ${d.othersMessages} received`, `threads: ${d.personalThreads} personal, ${d.groupThreads} group`],
    },
    { call: "hits <- dictionary_hits(msgs, owner)", output: hits.map((h) => `${pad(h.feature, 34)} ${h.count}`) },
    { call: "row <- faithful_features(msgs, window = months(12))", output: [...named, `# … ${d.features.length - 8} more of 577 in the full row`] },
    {
      call: `anonymize(row, k = ${d.k})`,
      output: [`  pid    wave gender age_band relationship`, `  ${p.pid}  ${p.wave}    ${p.gender}      ${p.age_band}    ${p.relationship}`, "# name, birth date and text: dropped before this step"],
    },
  ];
}
