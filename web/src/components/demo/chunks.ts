// What each stage appends to the printout: the Python call the 2026 pipeline makes (real function
// names from pipeline/src/fbgc_pipeline), then what it returned on the invented profile.
import type { DemoData } from "./types";

export interface Chunk {
  call: string;
  output: string[];
}

const pad = (s: string, n: number) => (s.length >= n ? s.slice(0, n - 1) + "…" : s.padEnd(n));
const time = (iso: string | null) => (iso ? iso.slice(0, 16).replace("T", " ") : "None");

export function chunks(d: DemoData): Chunk[] {
  const snippet = d.snippet.replace(/></g, ">\n<").split("\n").slice(0, 7);
  const rows = d.messages.slice(0, 6).map((m, i) => `${String(i + 1).padStart(2)}  ${pad(m.sender, 15)} ${time(m.sent_at)}  ${pad(m.text, 26)}`);
  const hits = [...d.hits].sort((a, b) => b.count - a.count).slice(0, 6);
  const named = d.features.slice(0, 8).map((f) => `${pad(`'${f.key}':`, 34)} ${d.values[f.key]},`);
  const p = d.participant;
  return [
    { call: `page = export / "${d.page}"`, output: snippet },
    {
      call: "threads = parse_messages_page(page)",
      output: [`${d.total} messages in ${d.personalThreads + d.groupThreads} threads; first ${Math.min(6, d.messages.length)}:`, ...rows, `… ${d.total - 6} more`],
    },
    {
      call: "owner = find_owner(threads)",
      output: [`'${d.owner}'   # ${d.ownerMessages} written, ${d.othersMessages} received`, `# ${d.personalThreads} personal threads, ${d.groupThreads} group`],
    },
    { call: "dictionary_counts(threads, owner, load_dictionary())", output: hits.map((h) => `${pad(`'${h.feature}':`, 38)} ${h.count},`) },
    { call: "row = faithful_features(pages, bounds, weekday_labels)  # 12-month window", output: ["{", ...named.map((l) => `  ${l}`), `  … ${d.features.length - 8} more of 577`, "}"] },
    {
      call: `anonymized_stage(info, row, "${d.label}")  # k = ${d.k}, a single invented row`,
      output: [`pid=${p.pid}  wave=${p.wave}  gender=${p.gender}  age_band=${p.age_band}  relationship=${p.relationship}`, "# name, birth date and message text: dropped before this step"],
    },
  ];
}
