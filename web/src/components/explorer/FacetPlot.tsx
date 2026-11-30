// The sorter bed: one panel per pocket group. With only x chosen, cards stack into 24 pockets
// (bars drawn as piles of card edges); with x and y, every card is a hole that glides to its new
// place whenever the mapping changes.
export interface Series {
  label: string;
  xs: number[];
  ys: number[] | null;
  ids: number[];
}

interface Props {
  panels: Series[];
  xName: string;
  yName: string;
  countLabel: string;
}

const W = 340, H = 240, L = 44, R = 10, T = 10, B = 30;
const BINS = 24;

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
  const width = (xhi - xlo) / BINS || 1;
  const counts = panels.map((p) => {
    const c = new Array(BINS).fill(0) as number[];
    p.xs.forEach((x) => (c[Math.min(BINS - 1, Math.floor((x - xlo) / width))] += 1));
    return c;
  });
  const allY = isHist ? counts.flat() : panels.flatMap((p) => p.ys ?? []);
  const ylo = isHist ? 0 : Math.min(...allY, 0), yhi = Math.max(...allY, 1e-9);
  const px = (x: number) => L + ((x - xlo) / (xhi - xlo || 1)) * (W - L - R);
  const py = (y: number) => T + (1 - (y - ylo) / (yhi - ylo || 1)) * (H - T - B);
  const xt = niceTicks(xlo, xhi), yt = niceTicks(ylo, yhi);
  const slot = (W - L - R) / BINS;

  return (
    <div className="facet-grid" style={{ gridTemplateColumns: `repeat(${Math.min(panels.length, 3)}, minmax(0, 1fr))` }}>
      {panels.map((p, k) => (
        <figure key={p.label} className="facet">
          {panels.length > 1 && <figcaption className="facet-tab dots">{`${p.label} · ${p.xs.length}`}</figcaption>}
          <svg viewBox={`0 0 ${W} ${H}`} className="bed" role="img" aria-label={`${p.label}: ${xName}${isHist ? "" : ` × ${yName}`}, n = ${p.xs.length}`}>
            <defs>
              <pattern id={`pile-${k}`} width="4" height="3" patternUnits="userSpaceOnUse">
                <rect width="4" height="2.1" className="pile-card" />
              </pattern>
            </defs>
            {yt.map((v) => <line key={`y${v}`} x1={L} x2={W - R} y1={py(v)} y2={py(v)} className="rule" />)}
            <line x1={L} x2={W - R} y1={H - B} y2={H - B} className="floor" />
            {isHist
              ? counts[k].map((c, i) => (
                  <rect
                    key={i}
                    className="pile"
                    x={L + i * slot + 0.8}
                    y={T}
                    width={slot - 1.6}
                    height={H - T - B}
                    fill={`url(#pile-${k})`}
                    style={{ clipPath: `inset(${((1 - c / (yhi || 1)) * 100).toFixed(2)}% 0 0 0)`, transitionDelay: `${i * 12}ms` }}
                  />
                ))
              : p.xs.map((x, i) => (
                  <rect
                    key={p.ids[i]}
                    className="punch"
                    x="-2"
                    y="-4"
                    width="4"
                    height="8"
                    rx="0.6"
                    style={{ transform: `translate(${px(x).toFixed(1)}px, ${py(p.ys![i]).toFixed(1)}px)`, transitionDelay: `${(p.ids[i] % 40) * 6}ms` }}
                  />
                ))}
            {xt.map((v) => <text key={`xt${v}`} x={px(v)} y={H - B + 16} textAnchor="middle" className="tick">{short(v)}</text>)}
            {yt.map((v) => <text key={`yt${v}`} x={L - 6} y={py(v) + 4} textAnchor="end" className="tick">{short(v)}</text>)}
          </svg>
        </figure>
      ))}
      <p className="axis-names">
        <code>x = {xName}</code> · <code>y = {isHist ? countLabel : yName}</code>
      </p>
    </div>
  );
}
