// Build-time data for the website: the synthetic dataset (data/synthetic) split into one small
// JSON array per feature, which the pages read at build time. Synthetic rows only.
import { copyFile, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { asyncBufferFromFile, parquetReadObjects } from "hyparquet";
import { compressors } from "hyparquet-compressors";

const web = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const synthetic = resolve(web, "..", "data", "synthetic");
const out = join(web, "public", "data", "synthetic");

const csv = (await readFile(join(synthetic, "participants.csv"), "utf-8")).trim().split("\n");
const header = csv[0].split(",");
const people = csv.slice(1).map((line) => Object.fromEntries(line.split(",").map((v, i) => [header[i], v])));
if (!people.every((p) => /^S\d{3,}$/.test(p.pid))) throw new Error("participants must be synthetic S-IDs");

const file = await asyncBufferFromFile(join(synthetic, "features.parquet"));
const rows = await parquetReadObjects({ file, compressors });
const byPid = new Map(rows.map((row) => [row.pid, row]));
const keys = Object.keys(rows[0]).filter((key) => key !== "pid");

await rm(out, { recursive: true, force: true });
await mkdir(join(out, "features"), { recursive: true });
const participants = people.map((p) => ({
  pid: p.pid,
  wave: Number(p.wave),
  gender: p.gender,
  relationship: p.relationship,
  messages: p.has_messages === "True",
  survey: p.has_survey === "True",
}));
await writeFile(join(out, "participants.json"), JSON.stringify(participants));
for (const key of keys) {
  const values = people.map((p) => {
    const value = byPid.get(p.pid)?.[key];
    return value === null || value === undefined || Number.isNaN(value) ? null : Number(value);
  });
  await writeFile(join(out, "features", `${key}.json`), JSON.stringify(values));
}
await writeFile(join(out, "index.json"), JSON.stringify({ rows: people.length, features: keys }));
console.log(`synthetic data: ${people.length} rows, ${keys.length} features -> public/data/synthetic`);

// The 2019 thesis and one of its aggregate figures, served from docs/thesis (no second copy in git).
const thesis = resolve(web, "..", "docs", "thesis");
const thesisOut = join(web, "public", "thesis");
await mkdir(thesisOut, { recursive: true });
for (const [from, to] of [
  ["tesi-finale-2019.pdf", "tesi-finale-2019.pdf"],
  [join("figures", "densitaconfronto.png"), "densitaconfronto.png"],
  [join("figures", "freqMF.png"), "freqMF.png"],
]) {
  await copyFile(join(thesis, from), join(thesisOut, to));
}
console.log("thesis: PDF and figure -> public/thesis");
