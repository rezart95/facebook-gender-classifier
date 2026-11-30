// The 2019 model as a 2019 artefact: the published formula, its terms on a comparable scale
// (estimate ÷ standard error), and the two published confusion tables as one mark per test profile.
import { useState } from "react";
import type { ModelStrings } from "../../i18n/model";
import Glyph from "../chart/Glyph";
import Tape from "../chart/Tape";
import HTape from "./HTape";
import { MATRIX, TERMS, TEST, THRESHOLDS, type Threshold } from "./thesis2019";
import "./model.css";

interface Props {
  s: ModelStrings["y2019"];
  lang: string;
}

const fill = (text: string, vars: Record<string, string | number>) => text.replace(/\{(\w+)\}/g, (_, k) => String(vars[k] ?? `{${k}}`));
const MINUS = "−";
/** Estimates and standard errors as the thesis table prints them: decimal point, four decimals. */
const raw = (v: number, digits: number) => (v < 0 ? MINUS : "") + Math.abs(v).toFixed(digits);

// The z scale of the weight chart.
const Z = 8;
const pct = (z: number) => ((z + Z) / (2 * Z)) * 100;

// The confusion table: one mark per test profile, on a fixed pitch.
const PX = 15, PY = 19, MW = 6.5, MH = 13;
const A0 = 70, B0 = A0 + 11 * PX + 26;
const ROW = { F: 46, M: 152 };
const MW_ = 330, MH_ = 196;
const at = (x0: number, cols: number, i: number, y0: number) => ({ x: x0 + (i % cols) * PX, y: y0 + Math.floor(i / cols) * PY });

// The accuracy tape: 50% to 100%.
const AX = (a: number) => 14 + (a - 50) * 6;
const BASELINE = (TEST.F / (TEST.F + TEST.M)) * 100;

export default function Model2019({ s, lang }: Props) {
  const [hover, setHover] = useState<string | null>(null);
  const [pinned, setPinned] = useState<string | null>(null);
  const [thr, setThr] = useState<Threshold>("0.5");
  const hot = hover ?? pinned;
  const t = s.test;
  const m = MATRIX[thr];
  const total = TEST.F + TEST.M;
  const num = (v: number, digits: number) => new Intl.NumberFormat(lang, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(v);
  const acc = ((m.ff + m.mm) / total) * 100;
  const below = acc < BASELINE;

  return (
    <div className="card then card-lift m19">
      <h2 id="m2019-title">{s.heading}</h2>

      <p className="formula">
        <span className="lhs">logit P(M) =</span>{" "}
        {TERMS.map((term, i) => (
          <span key={term.key}>
            {i > 0 && (term.est < 0 ? ` ${MINUS} ` : " + ")}
            <button
              type="button"
              className={`term ${hot === term.key ? "hot" : ""}`}
              aria-pressed={pinned === term.key}
              title={s.glosses[term.key]}
              onMouseEnter={() => setHover(term.key)}
              onMouseLeave={() => setHover(null)}
              onFocus={() => setHover(term.key)}
              onBlur={() => setHover(null)}
              onClick={() => setPinned(pinned === term.key ? null : term.key)}
            >
              {i === 0 ? raw(term.est, term.digits) : `${Math.abs(term.est).toFixed(term.digits)}·${term.key}`}
            </button>
          </span>
        ))}
      </p>
      <p className="fine">{s.formulaNote}</p>

      <div className="m19-grid">
        <div className="m19-model">
          <div className="wchart" role="table" aria-label={s.cols.bar}>
            <div className="wrow whead" role="row">
              <span role="columnheader">{s.cols.term}</span>
              <span role="columnheader" className="num">{s.cols.est}</span>
              <span role="columnheader" className="num se">{s.cols.se}</span>
              <span role="columnheader">{s.cols.bar}</span>
            </div>
            {TERMS.map((term) => (
              <div
                key={term.key}
                role="row"
                className={`wrow ${hot === term.key ? "hot" : ""} ${hot && hot !== term.key ? "dim" : ""}`}
                onMouseEnter={() => setHover(term.key)}
                onMouseLeave={() => setHover(null)}
              >
                <span role="cell" className="name">
                  <code>{term.key}</code>
                  <span className="gloss">{s.glosses[term.key]}</span>
                </span>
                <span role="cell" className="num">{raw(term.est, term.digits)}</span>
                <span role="cell" className="num se">{raw(term.se, term.digits)}</span>
                <span role="cell" className="barcell" aria-label={`z = ${raw(term.z, 2)}, p ${term.p.startsWith("<") ? term.p : `= ${term.p}`}`}>
                  <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                    <line className="zero" x1="50" x2="50" y1="0" y2="100" />
                    <rect className={`wbar ${term.z < 0 ? "open" : ""}`} x={Math.min(50, pct(term.z))} width={Math.abs(pct(term.z) - 50)} y="24" height="30" />
                    <line className="whisk" x1={pct(term.z - 1.96)} x2={pct(term.z + 1.96)} y1="76" y2="76" />
                    <line className="whisk" x1={pct(term.z - 1.96)} x2={pct(term.z - 1.96)} y1="66" y2="86" />
                    <line className="whisk" x1={pct(term.z + 1.96)} x2={pct(term.z + 1.96)} y1="66" y2="86" />
                  </svg>
                </span>
              </div>
            ))}
            <div className="wrow waxis" aria-hidden="true">
              <span />
              <span />
              <span className="se" />
              <HTape
                min={-Z}
                max={Z}
                ticks={[-8, -6, -4, -2, 0, 2, 4, 6, 8].map((v) => ({ v, label: v % 4 === 0 ? (v < 0 ? MINUS : "") + Math.abs(v) : undefined }))}
                ends={[s.towardF, s.towardM]}
                title={s.axis}
              />
            </div>
          </div>
          <p className="fine">{s.chartNote}</p>
        </div>

        <div className="m19-test">
          <p className="fit">
            {s.fit} <span className="cite">{s.fitCite}</span>
          </p>

          <h3>{t.heading}</h3>
          <p className="fine">
            {t.body} <span className="cite">{t.cite}</span>
          </p>
          <div className="seg" role="group" aria-label={t.threshold}>
            <span className="seg-label">{t.threshold}</span>
            {THRESHOLDS.map((v) => (
              <button key={v} type="button" aria-pressed={thr === v} onClick={() => setThr(v)}>
                {num(Number(v), 2)}
              </button>
            ))}
          </div>

          <svg className="matrix" viewBox={`0 0 ${MW_} ${MH_}`} role="img" aria-label={fill(t.matrixLabel, { t: num(Number(thr), 2), ...m })}>
            <text x={A0} y="14" className="mx-head">{t.calledF}</text>
            <text x={B0} y="14" className="mx-head">{t.calledM}</text>
            <line className="mx-rule" x1="0" x2={MW_} y1="126" y2="126" />
            <line className="mx-rule" x1={B0 - 13} x2={B0 - 13} y1="2" y2={MH_} />
            <g>
              <title>{t.rowF}</title>
              <Glyph kind="F" x={16} y={ROW.F + 22} r={8} />
              <text x="32" y={ROW.F + 28} className="mx-n">{TEST.F}</text>
            </g>
            <g>
              <title>{t.rowM}</title>
              <Glyph kind="M" x={14} y={ROW.M + 16} r={8} />
              <text x="32" y={ROW.M + 20} className="mx-n">{TEST.M}</text>
            </g>
            <text x={A0} y={ROW.F - 8} className="mx-count">{m.ff}</text>
            <text x={B0} y={ROW.F - 8} className="mx-count">{m.fm}</text>
            <text x={A0} y={ROW.M - 8} className="mx-count">{m.mf}</text>
            <text x={B0} y={ROW.M - 8} className="mx-count">{m.mm}</text>
            {Array.from({ length: TEST.F }, (_, i) => {
              const right = i < MATRIX["0.5"].ff;
              const p = right ? at(A0, 11, i, ROW.F) : at(B0, 4, i - MATRIX["0.5"].ff, ROW.F);
              return <rect key={`f${i}`} className={`unit ${right ? "" : "open"}`} width={MW} height={MH} rx="0.8" style={{ transform: `translate(${p.x}px, ${p.y}px)` }} />;
            })}
            {Array.from({ length: TEST.M }, (_, i) => {
              // Marks 0–2 are found at both thresholds; marks 3–5 are the three that 0.42 moves; the rest stay missed.
              const found = i < m.mm;
              const p = found ? at(B0, 4, i, ROW.M) : at(A0, 11, i < 6 ? i + 4 : i - 6, ROW.M);
              return (
                <rect
                  key={`m${i}`}
                  className={`unit ${found ? "" : "open"} ${i >= 3 && i < 6 ? "mover" : ""}`}
                  width={MW}
                  height={MH}
                  rx="0.8"
                  style={{ transform: `translate(${p.x}px, ${p.y}px)`, transitionDelay: `${(i - 3) * 90}ms` }}
                />
              );
            })}
          </svg>

          <svg className="acc-tape" viewBox="0 0 330 86" role="img" aria-label={fill(t.tapeLabel, { acc: num(acc, 1) })}>
            <line className="base-line" x1={AX(BASELINE)} x2={AX(BASELINE)} y1="15" y2="40" />
            <text className="tape-note" x={AX(BASELINE)} y="10" textAnchor="middle">{`${t.alwaysF} · ${num(BASELINE, 1)}%`}</text>
            <Tape
              x0={AX(50)}
              x1={AX(100)}
              y={40}
              h={11}
              fs={10.5}
              ticks={[50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100].map((v) => ({ x: AX(v), label: v % 10 === 0 ? String(v) : undefined }))}
              title={t.tape}
            />
            <g className="acc-mark" style={{ transform: `translateX(${AX(acc)}px)` }}>
              <rect className="unit" x={-MW / 2} y="25" width={MW} height={MH} rx="0.8" />
              <text className="tape-note" x={below ? -9 : 9} y="35" textAnchor={below ? "end" : "start"}>{`${t.model} · ${num(acc, 1)}%`}</text>
            </g>
          </svg>

          <dl className="stats" aria-live="polite">
            <div>
              <dt>{t.accuracy}</dt>
              <dd>{`${num(acc, 1)}%`}</dd>
            </div>
            <div>
              <dt>{t.foundM}</dt>
              <dd>{`${m.mm} ${t.of} ${TEST.M} · ${num((m.mm / TEST.M) * 100, 1)}%`}</dd>
            </div>
            <div>
              <dt>{t.foundF}</dt>
              <dd>{`${m.ff} ${t.of} ${TEST.F} · ${num((m.ff / TEST.F) * 100, 1)}%`}</dd>
            </div>
          </dl>
        </div>
      </div>
    </div>
  );
}
