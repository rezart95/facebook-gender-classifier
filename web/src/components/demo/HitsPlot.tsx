// Layer 3 (stage 4): the dictionary hits, one punched hole per occurrence.
interface Props {
  hits: { feature: string; count: number }[];
  title: string;
}

const W = 560, ROW = 26, L = 226, T = 10;

export default function HitsPlot({ hits, title }: Props) {
  const top = [...hits].sort((a, b) => b.count - a.count || a.feature.localeCompare(b.feature)).slice(0, 8);
  const max = Math.max(...top.map((h) => h.count), 1);
  const pitch = Math.min(13, (W - L - 40) / max);
  const H = T * 2 + top.length * ROW;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="plot" role="img" aria-label={`${title}: ${top.map((h) => `${h.feature} ${h.count}`).join(", ")}`}>
      <path d={`M14,0H${W}V${H}H0V14Z`} className="sheet" />
      {top.map((h, i) => (
        <g key={h.feature} transform={`translate(0 ${T + i * ROW + ROW / 2})`}>
          <text x={L - 10} y="4" textAnchor="end" className="key">{h.feature.replace(/^dict_/, "")}</text>
          {Array.from({ length: h.count }, (_, k) => (
            <rect key={k} className="bar" style={{ animationDelay: `${i * 40 + k * 18}ms` }} x={L + k * pitch} y={-6} width="5.2" height="12" rx="0.8" />
          ))}
          <text x={L + h.count * pitch + 6} y="4" className="n">{h.count}</text>
        </g>
      ))}
    </svg>
  );
}
