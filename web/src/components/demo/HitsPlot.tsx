// Layer 3 (stage 4): dictionary hits as geom_col, patched below the message plot.
interface Props {
  hits: { feature: string; count: number }[];
  title: string;
}

const W = 560, ROW = 22, L = 230, R = 34, T = 8;

export default function HitsPlot({ hits, title }: Props) {
  const top = [...hits].sort((a, b) => b.count - a.count || a.feature.localeCompare(b.feature)).slice(0, 8);
  const max = Math.max(...top.map((h) => h.count), 1);
  const H = T + top.length * ROW + 26;
  const px = (v: number) => L + (v / max) * (W - L - R);
  const ticks = Array.from({ length: max + 1 }, (_, i) => i).filter((v) => max <= 5 || v % 2 === 0);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="plot" role="img" aria-label={title}>
      <rect x={L} y={T} width={W - L - R} height={top.length * ROW} className="panel-bg" />
      {ticks.map((v) => <line key={v} x1={px(v)} x2={px(v)} y1={T} y2={T + top.length * ROW} className="grid" />)}
      {top.map((h, i) => (
        <g key={h.feature}>
          <text x={L - 8} y={T + i * ROW + 15} textAnchor="end" className="tick mono-tick">{h.feature.replace(/^dict_/, "")}</text>
          <rect className="bar" style={{ animationDelay: `${i * 40}ms` }} x={L} y={T + i * ROW + 4} width={px(h.count) - L} height={ROW - 8} />
        </g>
      ))}
      {ticks.map((v) => <text key={v} x={px(v)} y={T + top.length * ROW + 16} textAnchor="middle" className="tick">{v}</text>)}
    </svg>
  );
}
