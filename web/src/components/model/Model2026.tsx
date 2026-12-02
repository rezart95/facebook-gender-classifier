// The 2026 demo classifier, redrawn in the browser from the build-time fit on the SYNTHETIC deck:
// its weights, the 367 cards piled along predicted P(M) with a threshold the reader moves, and one
// card's contributions adding up to its logit. Not a study result.
import { useMemo, useRef, useState } from "react";
import type { ModelStrings } from "../../i18n/model";
import Glyph from "../chart/Glyph";
import Tape from "../chart/Tape";
import HTape from "./HTape";
import "./model.css";

export interface DemoData {
  pid: string[];
  truth: string[];
  /** Out-of-fold P(M) per card. */
  prob: number[];
  fold: number[];
  /** Standardized feature values per card. */
  x: number[][];
  /** Per fold: one weight per feature, then the intercept. */
  weights: number[][];
  keys: string[];
  /** Catalogue definition of each feature, shown as a tooltip. */
  full: string[];
  baseline: number;
  folds: number;
}

interface Props {
  data: DemoData;
  s: ModelStrings["y2026"];
  lang: string;
}

const fill = (text: string, vars: Record<string, string | number>) => text.replace(/\{(\w+)\}/g, (_, k) => String(vars[k] ?? `{${k}}`));
const MINUS = "−";
const signed = (v: number, digits: number) => (v < 0 ? MINUS : "+") + Math.abs(v).toFixed(digits);
const logit = (p: number) => Math.log(p / (1 - p));

// Deck geometry, in the SVG's own units.
const VW = 600;
const X = (p: number) => 30 + p * 540;
const CW = 13, GAP = 1.5;
const VH = 370;
const BASE: Record<string, number> = { F: 216, M: 306 };
const TAPE_Y = 316, TAPE_H = 12;
const T_MIN = 0.05, T_MAX = 0.95;

export default function Model2026({ data, s, lang }: Props) {
  const n = data.prob.length;
  const D = data.keys.length;
  const svg = useRef<SVGSVGElement>(null);
  const [t, setT] = useState(0.5);
  const [hoverCard, setHoverCard] = useState<number | null>(null);
  const [hoverFeat, setHoverFeat] = useState<number | null>(null);
  const [pinnedFeat, setPinnedFeat] = useState<number | null>(null);
  const hot = hoverFeat ?? pinnedFeat;
  const num = (v: number, digits: number) => new Intl.NumberFormat(lang, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(v);

  const model = useMemo(() => {
    const order = data.prob.map((_, i) => i).sort((a, b) => data.prob[a] - data.prob[b] || a - b);
    // Pile the cards at their exact P(M): each goes on the lowest level where it overlaps no other.
    const pos: { x: number; level: number }[] = new Array(n);
    const levels: Record<string, number> = { F: 0, M: 0 };
    for (const g of ["F", "M"]) {
      const last: number[] = [];
      for (const i of order) {
        if (data.truth[i] !== g) continue;
        const x = X(data.prob[i]);
        let level = last.findIndex((v) => v + CW + GAP <= x);
        if (level < 0) level = last.push(x) - 1;
        else last[level] = x;
        pos[i] = { x, level };
      }
      levels[g] = last.length;
    }
    const pitch = Math.min(9, 150 / levels.F, 56 / levels.M);
    const mean = Array.from({ length: D + 1 }, (_, j) => data.weights.reduce((a, w) => a + w[j], 0) / data.weights.length);
    const lo = mean.map((_, j) => Math.min(...data.weights.map((w) => w[j])));
    const hi = mean.map((_, j) => Math.max(...data.weights.map((w) => w[j])));
    // Features in order of weight, strongest first; the same order drives every card's waterfall.
    const feats = data.keys.map((_, j) => j).sort((a, b) => Math.abs(mean[b]) - Math.abs(mean[a]));
    const wMax = Math.ceil(Math.max(...data.weights.flat().map(Math.abs)) * 10) / 10 + 0.1;
    // How far from zero each card's walk strays; the waterfall's scale covers 95% of the deck.
    const reach = data.x.map((r, i) => {
      const w = data.weights[data.fold[i]];
      let c = w[D], far = Math.abs(c);
      for (const j of feats) far = Math.max(far, Math.abs((c += w[j] * r[j])));
      return far;
    });
    const reach95 = [...reach].sort((a, b) => a - b)[Math.floor(0.95 * (n - 1))];
    const nM = data.truth.filter((g) => g === "M").length;
    // Open on the M card the demo is surest about.
    const first = order.filter((i) => data.truth[i] === "M").at(-1) ?? 0;
    return { order, pos, levels, pitch, mean, lo, hi, feats, wMax, reach, reach95, nM, first };
  }, [data, n, D]);

  const [picked, setPicked] = useState(model.first);
  const cardY = (i: number) => BASE[data.truth[i]] - (model.pos[i].level + 1) * model.pitch;
  const cardH = model.pitch - 1.3;

  // The confusion matrix at the current threshold.
  let ff = 0, fm = 0, mf = 0, mm = 0;
  for (let i = 0; i < n; i++) {
    const calledM = data.prob[i] > t;
    if (data.truth[i] === "M") calledM ? mm++ : mf++;
    else calledM ? fm++ : ff++;
  }
  const acc = ((ff + mm) / n) * 100;
  const recall = (mm / model.nM) * 100;

  const nearest = (e: React.PointerEvent | React.MouseEvent): number | null => {
    const box = svg.current?.getBoundingClientRect();
    if (!box) return null;
    const px = ((e.clientX - box.left) / box.width) * VW;
    const py = ((e.clientY - box.top) / box.height) * VH;
    let best: number | null = null, bestD = 1.6;
    for (let i = 0; i < n; i++) {
      const dx = (model.pos[i].x - px) / CW;
      const dy = (cardY(i) + cardH / 2 - py) / model.pitch;
      const d = dx * dx + dy * dy;
      if (d < bestD) (best = i), (bestD = d);
    }
    return best;
  };
  const step = (by: number) => {
    const at = model.order.indexOf(picked);
    setPicked(model.order[(at + by + n) % n]);
  };

  // The picked card's walk from the intercept to its logit, with the fold model that never saw it.
  const w = data.weights[data.fold[picked]];
  // Symmetric around zero, like the weights: left is toward F, right toward M. It widens for an extreme card.
  const R = Math.ceil(Math.max(model.reach95, model.reach[picked]) * 2) / 2;
  const L = (v: number) => ((Math.min(R, Math.max(-R, v)) + R) / (2 * R)) * 100;
  const Wp = (v: number) => ((v + model.wMax) / (2 * model.wMax)) * 100;
  let cum = 0;
  const rows = [{ j: D, step: w[D] }, ...model.feats.map((j) => ({ j, step: w[j] * data.x[picked][j] }))].map((r) => {
    const from = cum;
    cum += r.step;
    return { ...r, from, to: cum };
  });
  const total = cum;
  const pM = 1 / (1 + Math.exp(-total));
  const tLine = L(logit(t));
  const calledPicked = data.prob[picked] > t ? "M" : "F";
  const hotName = hot !== null ? s.features[data.keys[hot]] ?? data.keys[hot] : "";
  const weightTicks = [-0.5, -0.25, 0, 0.25, 0.5].map((v) => ({ v, label: Math.abs(v) === 0.25 ? undefined : (v < 0 ? MINUS : "") + num(Math.abs(v), v === 0 ? 0 : 1) }));
  const addTicks = Array.from({ length: Math.round(R * 4) + 1 }, (_, k) => -R + k / 2).map((v) => ({ v, label: Number.isInteger(v) ? (v < 0 ? MINUS : "") + Math.abs(v) : undefined }));

  return (
    <div className="m26">
      <h2 id="m2026-title">{s.heading}</h2>
      <p className="lede">{fill(s.lede, { folds: data.folds, n })}</p>

      <div className="m26-grid">
        <div className="card card-lift m26-table">
          <p className="chart-label dots">{s.label}</p>
          <div className="picker">
            <p aria-live="polite">
              <span className="pid dots">{`${s.card} ${data.pid[picked]}`}</span>
              <span>{`${s.labelled} ${data.truth[picked]} · ${s.called} ${calledPicked} · P(M) ${num(pM, 2)}`}</span>
            </p>
            <div className="picker-keys">
              <button type="button" onClick={() => step(-1)}>{s.prev}</button>
              <button type="button" onClick={() => step(1)}>{s.next}</button>
            </div>
          </div>

          <div className="ftable" role="table">
            <div className="frow fhead" role="row">
              <span role="columnheader">{s.cols.feature}</span>
              <span role="columnheader" className="wt">{s.cols.weight}</span>
              <span role="columnheader" className="num val">{s.cols.value}</span>
              <span role="columnheader" className="add">{s.cols.adds}</span>
            </div>
            {rows.map((r) => {
              const feature = r.j < D;
              const key = feature ? data.keys[r.j] : "";
              return (
                <div key={r.j} role="row" className={`frow ${hot === r.j ? "hot" : ""}`}>
                  <span role="cell" className="name">
                    {feature ? (
                      <button
                        type="button"
                        className="feat"
                        aria-pressed={pinnedFeat === r.j}
                        title={data.full[r.j]}
                        onMouseEnter={() => setHoverFeat(r.j)}
                        onMouseLeave={() => setHoverFeat(null)}
                        onFocus={() => setHoverFeat(r.j)}
                        onBlur={() => setHoverFeat(null)}
                        onClick={() => setPinnedFeat(pinnedFeat === r.j ? null : r.j)}
                      >
                        <span>{s.features[key] ?? key}</span>
                        <code>{key}</code>
                      </button>
                    ) : (
                      <span className="plain">{s.intercept}</span>
                    )}
                  </span>
                  <span role="cell" className="barcell wt" aria-label={`${s.cols.weight} ${signed(model.mean[r.j], 2)}`}>
                    <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                      <line className="zero" x1="50" x2="50" y1="0" y2="100" />
                      <rect className={`wbar ${model.mean[r.j] < 0 ? "open" : ""}`} x={Math.min(50, Wp(model.mean[r.j]))} width={Math.abs(Wp(model.mean[r.j]) - 50)} y="24" height="30" />
                      <line className="whisk" x1={Wp(model.lo[r.j])} x2={Wp(model.hi[r.j])} y1="76" y2="76" />
                      <line className="whisk" x1={Wp(model.lo[r.j])} x2={Wp(model.lo[r.j])} y1="66" y2="86" />
                      <line className="whisk" x1={Wp(model.hi[r.j])} x2={Wp(model.hi[r.j])} y1="66" y2="86" />
                    </svg>
                  </span>
                  <span role="cell" className="num val">{feature ? `${signed(data.x[picked][r.j], 2)} ${s.sd}` : ""}</span>
                  <span role="cell" className="barcell add" aria-label={signed(r.step, 2)} title={signed(r.step, 2)}>
                    <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                      <line className="zero" x1={L(0)} x2={L(0)} y1="0" y2="100" />
                      <line className="thr-line" x1={tLine} x2={tLine} y1="0" y2="100" />
                      <line className="link" x1={L(r.from)} x2={L(r.from)} y1="0" y2="24" />
                      <line className="link" x1={L(r.to)} x2={L(r.to)} y1="54" y2="100" />
                      <rect className={`wbar ${r.step < 0 ? "open" : ""}`} x={Math.min(L(r.from), L(r.to))} width={Math.abs(L(r.to) - L(r.from))} y="24" height="30" />
                    </svg>
                  </span>
                </div>
              );
            })}
            <div className="frow fsum" role="row">
              <span role="cell" className="name sum">
                <span className="plain">{s.sum}</span>
                <span className="sumtext">{`logit ${signed(total, 2)} · P(M) ${num(pM, 2)}`}</span>
              </span>
              <span role="cell" className="barcell add">
                <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                  <line className="zero" x1={L(0)} x2={L(0)} y1="0" y2="100" />
                  <line className="thr-line" x1={tLine} x2={tLine} y1="0" y2="100" />
                  <line className="link" x1={L(total)} x2={L(total)} y1="0" y2="22" />
                  <rect className="end" x={L(total) - 1.3} width="2.6" y="22" height="56" />
                </svg>
              </span>
            </div>
            <div className="frow faxis" aria-hidden="true">
              <span className="name" />
              <HTape min={-model.wMax} max={model.wMax} ticks={weightTicks} ends={[s.towardF, s.towardM]} title={s.weightAxis} />
              <span className="val" />
              <HTape min={-R} max={R} ticks={addTicks} ends={[s.towardF, s.towardM]} title={s.addsAxis} />
            </div>
          </div>
          <p className="fine">{fill(s.tableNote, { folds: data.folds })}</p>
        </div>

        <div className="m26-deck">
          <p className="chart-label dots">{s.label}</p>
          <div className="deck-plot">
            <svg
              ref={svg}
              viewBox={`0 0 ${VW} ${VH}`}
              role="img"
              aria-label={fill(s.deckLabel, { n })}
              onPointerMove={(e) => setHoverCard(nearest(e))}
              onPointerLeave={() => setHoverCard(null)}
              onClick={(e) => {
                const i = nearest(e);
                if (i !== null) setPicked(i);
              }}
              className={hoverCard !== null ? "can-pick" : ""}
            >
              {(["F", "M"] as const).map((g) => (
                <g key={g}>
                  <line className="floor" x1={X(0) - 8} x2={X(1) + 8} y1={BASE[g] + 0.5} y2={BASE[g] + 0.5} />
                  <Glyph kind={g} x={g === "F" ? 13 : 11} y={BASE[g] - (g === "F" ? 26 : 13)} r={6.5} />
                  <text className="deck-n" x={X(0)} y={g === "F" ? 58 : BASE.F + 24}>{`${s.calledF} · ${g === "F" ? ff : mf}`}</text>
                  <text className="deck-n" x={X(1)} y={g === "F" ? 58 : BASE.F + 24} textAnchor="end">{`${g === "F" ? fm : mm} · ${s.calledM}`}</text>
                </g>
              ))}
              {data.prob.map((p, i) => {
                const calledM = p > t;
                const wrong = calledM !== (data.truth[i] === "M");
                const push = hot === null ? "" : data.weights[data.fold[i]][hot] * data.x[i][hot] > 0 ? "push-m" : "push-f";
                return <rect key={i} className={`dcard ${hot === null && wrong ? "wrong" : ""} ${push}`} x={model.pos[i].x - CW / 2} y={cardY(i)} width={CW} height={cardH} />;
              })}
              {hoverCard !== null && hoverCard !== picked && (
                <rect className="ring soft" x={model.pos[hoverCard].x - CW / 2 - 1.5} y={cardY(hoverCard) - 1.5} width={CW + 3} height={cardH + 3} />
              )}
              <g className="pick">
                <rect className="ring" x={model.pos[picked].x - CW / 2 - 2} y={cardY(picked) - 2} width={CW + 4} height={cardH + 4} />
                <text className="pick-id" x={model.pos[picked].x} y={cardY(picked) - 7} textAnchor="middle">{data.pid[picked]}</text>
              </g>
              <g className="thr" style={{ transform: `translateX(${X(t)}px)` }}>
                <line x1="0" x2="0" y1="30" y2={TAPE_Y} />
                <text x="0" y="22" textAnchor="middle">{`${s.threshold} ${num(t, 2)}`}</text>
              </g>
              <Tape
                x0={X(0)}
                x1={X(1)}
                y={TAPE_Y}
                h={TAPE_H}
                fs={12}
                ticks={Array.from({ length: 21 }, (_, k) => ({ x: X(k / 20), label: k % 2 === 0 ? num(k / 20, k === 0 || k === 20 ? 0 : 1) : undefined }))}
                title={s.deckAxis}
              />
            </svg>
            <label className="visually-hidden" htmlFor="m26-threshold">{s.threshold}</label>
            <input
              id="m26-threshold"
              className="thr-input"
              type="range"
              min={T_MIN}
              max={T_MAX}
              step={0.01}
              value={t}
              onChange={(e) => setT(Number(e.target.value))}
              aria-valuetext={num(t, 2)}
              style={{
                left: `calc(${(X(T_MIN) / VW) * 100}% - 9px)`,
                width: `calc(${((X(T_MAX) - X(T_MIN)) / VW) * 100}% + 18px)`,
                top: `${((TAPE_Y + TAPE_H) / VH) * 100}%`,
              }}
            />
          </div>
          <p className="visually-hidden" aria-live="polite">
            {fill(s.live, { t: num(t, 2), acc: num(acc, 1), mm, nm: model.nM, base: num(data.baseline * 100, 1) })}
          </p>
          <dl className="stats">
            <div>
              <dt>{s.accuracy}</dt>
              <dd>{`${num(acc, 1)}%`}</dd>
            </div>
            <div>
              <dt>{s.foundM}</dt>
              <dd>{`${mm} / ${model.nM} · ${num(recall, 1)}%`}</dd>
            </div>
            <div>
              <dt>{s.alwaysF}</dt>
              <dd>{`${num(data.baseline * 100, 1)}%`}</dd>
            </div>
          </dl>
          <p className="fine">{hot === null ? s.legend : fill(s.legendHot, { feature: hotName })}</p>
          <p className="fine">{s.match}</p>
        </div>
      </div>
    </div>
  );
}
