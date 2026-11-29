// Stage 5: the profile's feature row. Stage 6: the same row after anonymization; the name is gone,
// a pseudonym stands in, and the friend count is rounded to the nearest ten.
import type { DemoData } from "./types";

interface Props {
  data: DemoData;
  anonymized: boolean;
  kNote: string;
  fake: string;
}

const fmt = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(2));

export default function RowTable({ data, anonymized, kNote, fake }: Props) {
  const id = anonymized ? String(data.participant.pid) : `${data.owner} (${fake})`;
  return (
    <div className="row-table">
      <table>
        <caption className="mono">{anonymized ? `pid = ${id}` : `owner = ${id}`}</caption>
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
                <td>{f.unit.split("_").flatMap((part, i) => (i ? [<wbr key={i} />, `_${part}`] : [part]))}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {anonymized && (
        <p className="k-note">
          <code>{`wave ${data.participant.wave} · gender ${data.participant.gender} · age_band ${data.participant.age_band} · relationship ${data.participant.relationship}`}</code>
          <br />
          {kNote}
        </p>
      )}
    </div>
  );
}
