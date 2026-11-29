// facet_wrap of geom_point (x and y mapped) or geom_histogram (x only), in ggplot's grey theme.
export interface Series {
  label: string;
  xs: number[];
  ys: number[] | null;
}

interface Props {
  panels: Series[];
  xName: string;
  yName: string;
  countLabel: string;
}

const W = 340, H = 240, L = 44, R = 10, T = 8, B = 30;

function niceTicks(lo: number, hi: number, n = 4): number[] {
  if (hi <= lo) return [lo];
  const raw = (hi - lo) / n;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * pow).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Number(v.toFixed(10)));
  return out;
}
const short = (v: number) => (Math.abs(v) >= 1000 ? `${+(v / 1000).toFixed(1)}k` : `${+v.toFixed(2)}`);

export default function FacetPlot({ panels, xName, yName, countLabel }: Props) {
  const allX = panels.flatMap((p) => p.xs);
  const xlo = Math.min(...allX, 0), xhi = Math.max(...allX, 1e-9);
  const isHist = panels.every((p) => p.ys === null);
  const bins = 24;
  const width = (xhi - xlo) / bins || 1;
  const counts = panels.map((p) => {
    const c = new Array(bins).fill(0) as number[];
    p.xs.forEach((x) => (c[Math.min(bins - 1, Math.floor((x - xlo) / width))] += 1));
    return c;
  });
  const allY = isHist ? counts.flat() : panels.flatMap((p) => p.ys ?? []);
  const ylo = isHist ? 0 : Math.min(...allY, 0), yhi = Math.max(...allY, 1e-9);
  const px = (x: number) => L + ((x - xlo) / (xhi - xlo || 1)) * (W - L - R);
  const py = (y: number) => T + (1 - (y - ylo) / (yhi - ylo || 1)) * (H - T - B);
  const xt = niceTicks(xlo, xhi), yt = niceTicks(ylo, yhi);

  return (
    <div className="facet-grid" style={{ gridTemplateColumns: `repeat(${Math.min(panels.length, 3)}, minmax(0, 1fr))` }}>
      {panels.map((p, k) => (
        <figure key={p.label} className="facet">
          {panels.length > 1 && <figcaption className="facet-strip">{p.label}</figcaption>}
          <svg viewBox={`0 0 ${W} ${H}`} className="plot" role="img" aria-label={`${p.label}: ${xName}${isHist ? "" : ` × ${yName}`}, n = ${p.xs.length}`}>
            <rect x={L} y={T} width={W - L - R} height={H - T - B} className="panel-bg" />
            {xt.map((v) => <line key={`x${v}`} x1={px(v)} x2={px(v)} y1={T} y2={H - B} className="grid" />)}
            {yt.map((v) => <line key={`y${v}`} x1={L} x2={W - R} y1={py(v)} y2={py(v)} className="grid" />)}
            {isHist
              ? counts[k].map((c, i) =>
                  c > 0 ? <rect key={i} className="bar" x={px(xlo + i * width)} y={py(c)} width={Math.max(1, px(xlo + (i + 1) * width) - px(xlo + i * width) - 0.6)} height={py(0) - py(c)} /> : null,
                )
              : p.xs.map((x, i) => <circle key={i} className="pt" cx={px(x)} cy={py(p.ys![i])} r={3.2} />)}
            {xt.map((v) => <text key={`xt${v}`} x={px(v)} y={H - B + 15} textAnchor="middle" className="tick">{short(v)}</text>)}
            {yt.map((v) => <text key={`yt${v}`} x={L - 6} y={py(v) + 4} textAnchor="end" className="tick">{short(v)}</text>)}
          </svg>
        </figure>
      ))}
      <p className="axis-names mono">
        x = {xName} · y = {isHist ? countLabel : yName}
      </p>
    </div>
  );
}
