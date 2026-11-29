// Explore the synthetic dataset by writing (and editing) a ggplot call.
import { useEffect, useMemo, useState } from "react";
import FacetPlot, { type Series } from "./FacetPlot";
import type { ExplorerStrings, Feature } from "./types";
import "./explorer.css";

interface Person {
  pid: string;
  wave: number;
  gender: string;
  relationship: string;
}
type Facet = "none" | "wave" | "gender" | "relationship";

const cache = new Map<string, Promise<(number | null)[]>>();
const load = (key: string) => {
  if (!cache.has(key)) cache.set(key, fetch(`/data/synthetic/features/${key}.json`).then((r) => r.json()));
  return cache.get(key)!;
};

interface Props {
  features: Feature[];
  s: ExplorerStrings;
}

export default function DataExplorer({ features, s }: Props) {
  const [people, setPeople] = useState<Person[] | null>(null);
  const [x, setX] = useState("msg_days_active");
  const [y, setY] = useState("msg_count");
  const [facet, setFacet] = useState<Facet>("wave");
  const [cols, setCols] = useState<Record<string, (number | null)[]>>({});
  const [error, setError] = useState(false);
  const byKey = useMemo(() => new Map(features.map((f) => [f.key, f])), [features]);
  const families = useMemo(() => [...new Set(features.map((f) => f.family))], [features]);

  useEffect(() => {
    fetch("/data/synthetic/participants.json").then((r) => r.json()).then(setPeople).catch(() => setError(true));
  }, []);
  useEffect(() => {
    const keys = [x, y].filter((k) => k !== "" && !(k in cols));
    Promise.all(keys.map(async (k) => [k, await load(k)] as const))
      .then((pairs) => pairs.length && setCols((c) => ({ ...c, ...Object.fromEntries(pairs) })))
      .catch(() => setError(true));
  }, [x, y, cols]);

  const ready = people && cols[x] && (y === "" || cols[y]);
  const { panels, removed } = useMemo(() => {
    if (!ready) return { panels: [] as Series[], removed: 0 };
    const groups = new Map<string, Series>();
    let dropped = 0;
    people.forEach((p, i) => {
      const xv = cols[x][i], yv = y === "" ? 0 : cols[y][i];
      if (xv === null || yv === null) return void (dropped += 1);
      const label = facet === "none" ? "all" : `${facet}: ${p[facet]}`;
      if (!groups.has(label)) groups.set(label, { label, xs: [], ys: y === "" ? null : [] });
      const g = groups.get(label)!;
      g.xs.push(xv);
      g.ys?.push(yv);
    });
    return { panels: [...groups.values()].sort((a, b) => a.label.localeCompare(b.label)), removed: dropped };
  }, [ready, people, cols, x, y, facet]);

  const select = (value: string, set: (v: string) => void, label: string, allowNone: boolean) => (
    <select value={value} onChange={(e) => set(e.target.value)} aria-label={label}>
      {allowNone && <option value="">{s.none}</option>}
      {families.map((fam) => (
        <optgroup key={fam} label={fam}>
          {features.filter((f) => f.family === fam).map((f) => <option key={f.key} value={f.key}>{f.key}</option>)}
        </optgroup>
      ))}
    </select>
  );
  const xs = panels.flatMap((p) => p.xs);
  const mean = xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;
  const median = xs.length ? [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)] : 0;

  return (
    <div className="explorer">
      <div className="console call" role="group" aria-label={s.mapping}>
        <span className="prompt">&gt; </span>ggplot(synthetic, aes(
        <span className="arg">x = {select(x, setX, "x", false)},</span>{" "}
        <span className="arg">y = {select(y, setY, "y", true)}</span>)) +
        <br />
        <span className="indent">{y === "" ? "geom_histogram(bins = 24)" : "geom_point()"} +</span>{" "}
        <span className="arg">
          facet_wrap(~{" "}
          <select value={facet} onChange={(e) => setFacet(e.target.value as Facet)} aria-label={s.facet}>
            {(["none", "wave", "gender", "relationship"] as Facet[]).map((f) => <option key={f} value={f}>{f === "none" ? s.none : f}</option>)}
          </select>
          )
        </span>
      </div>
      <dl className="described">
        {[x, y].filter(Boolean).map((k) => (
          <div key={k}><dt className="mono">{k}</dt><dd>{byKey.get(k)?.label} <span className="unit">({byKey.get(k)?.unit})</span></dd></div>
        ))}
      </dl>
      {error && <p className="console out">{`## Error: ${s.loadError}`}</p>}
      {!ready && !error && <p className="console out">{`## ${s.loading}`}</p>}
      {ready && (
        <>
          <FacetPlot panels={panels} xName={x} yName={y} countLabel={s.count} />
          <div className="console out readout">
            {removed > 0 && <div>{`## Warning: Removed ${removed} rows containing missing values.`}</div>}
            <div>{`## summary(${x}): n = ${xs.length}, mean = ${mean.toFixed(2)}, median = ${median.toFixed(2)}`}</div>
          </div>
        </>
      )}
    </div>
  );
}
