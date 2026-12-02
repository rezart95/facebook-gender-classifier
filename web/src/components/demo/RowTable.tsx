// Stage 5: the profile's feature row. Stage 6: the same row after anonymization; the name is
// struck out, a pseudonym stands in, and the friend count is rounded to the nearest ten.
import type { DemoData } from "./types";

interface Props {
  data: DemoData;
  anonymized: boolean;
  kNote: string;
  fake: string;
  rounded: string;
  title: string;
}

/** The anonymizer rounds these to the nearest ten (pipeline: anonymize/tables.py). */
const ROUNDED = new Set(["friends_accepted"]);
const fmt = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(2));

export default function RowTable({ data, anonymized, kNote, fake, rounded, title }: Props) {
  const p = data.participant;
  return (
    <div className={`row-table ${anonymized ? "anon" : ""}`}>
      <table aria-label={title}>
        <caption className="mono">
          <span className="who">{`owner = ${data.owner} (${fake})`}</span>
          {anonymized && <span className="pid">{`pid = ${p.pid}`}</span>}
        </caption>
        <thead>
          <tr>
            <th scope="col">feature</th>
            <th scope="col">value</th>
            <th scope="col">unit</th>
          </tr>
        </thead>
        <tbody>
          {data.features.map((f) => {
            const v = anonymized ? data.anonymized[f.key] : data.values[f.key];
            return (
              <tr key={f.key}>
                <th scope="row" title={f.label}><code>{f.key}</code></th>
                <td>{v === undefined ? "NA" : fmt(v)}</td>
                <td>
                  {f.unit.split("_").flatMap((part, i) => (i ? [<wbr key={i} />, `_${part}`] : [part]))}
                  {anonymized && ROUNDED.has(f.key) && <span className="rounded">{rounded}</span>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {anonymized && (
        <p className="k-note">
          <code>{`wave ${p.wave} · gender ${p.gender} · age_band ${p.age_band} · relationship ${p.relationship}`}</code>
          <span>{kNote}</span>
        </p>
      )}
    </div>
  );
}
