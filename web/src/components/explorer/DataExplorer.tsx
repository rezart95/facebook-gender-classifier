// Sort the synthetic deck yourself: pick the feature to sort by, optionally one to plot against,
// and how to split the pockets. One control re-files the whole deck at once.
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
const FACETS: Facet[] = ["none", "wave", "gender", "relationship"];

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
  const [x, setX] = useState("msg_contacts_female_share");
  const [y, setY] = useState("");
  const [facet, setFacet] = useState<Facet>("gender");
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
      const label = facet === "none" ? "367" : `${s.facets[facet]} ${p[facet]}`;
      if (!groups.has(label)) groups.set(label, { label, xs: [], ys: y === "" ? null : [], ids: [] });
      const g = groups.get(label)!;
      g.xs.push(xv);
      g.ys?.push(yv);
      g.ids.push(i);
    });
    return { panels: [...groups.values()].sort((a, b) => a.label.localeCompare(b.label)), removed: dropped };
  }, [ready, people, cols, x, y, facet, s.facets]);

  const select = (value: string, set: (v: string) => void, id: string, allowNone: boolean) => (
    <select id={id} value={value} onChange={(e) => set(e.target.value)}>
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
      <div className="panel">
        <div className="control">
          <label htmlFor="sort-x" className="dots">{s.sortBy}</label>
          {select(x, setX, "sort-x", false)}
        </div>
        <div className="control">
          <label htmlFor="sort-y" className="dots">{s.against}</label>
          {select(y, setY, "sort-y", true)}
        </div>
        <div className="control">
          <label htmlFor="sort-facet" className="dots">{s.splitBy}</label>
          <select id="sort-facet" value={facet} onChange={(e) => setFacet(e.target.value as Facet)}>
            {FACETS.map((f) => <option key={f} value={f}>{f === "none" ? s.none : s.facets[f]}</option>)}
          </select>
        </div>
      </div>
      <dl className="described">
        {[x, y].filter(Boolean).map((k) => (
          <div key={k}>
            <dt><code>{k}</code></dt>
            <dd>{byKey.get(k)?.label} <span className="unit">({byKey.get(k)?.unit})</span></dd>
          </div>
        ))}
      </dl>
      <div className="bed-wrap">
        {error && <p className="status dots">{s.loadError}</p>}
        {!ready && !error && <p className="status dots">{s.loading}</p>}
        {ready && (
          <>
            <FacetPlot panels={panels} xName={x} yName={y} countLabel={s.count} />
            <div className="readout dots" aria-live="polite">
              <p>{s.summary.replace("{n}", String(xs.length)).replace("{mean}", mean.toFixed(2)).replace("{median}", median.toFixed(2))}</p>
              {removed > 0 && <p className="rejected">{s.rejected.replace("{n}", String(removed))}</p>}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
