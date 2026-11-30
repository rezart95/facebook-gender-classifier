// The landing story. One sticky stage, ten scrolled steps: an invented 2015 profile page comes apart,
// its messages are punched onto a card, split by sender, counted into words, punched into a row of
// numbers and stripped of the name; then a synthetic deck of 367 cards is filed by a sorter into the
// then-and-now figure, and finally a demo classifier sends every card to a female or male pile.
import { useEffect, useMemo, useRef, useState } from "react";
import { CARD_H, CARD_W, COLS, HOLE_H, HOLE_W, colX, rowY } from "../../lib/card";
import type { StoryData, StoryStrings } from "./types";
import "./story.css";

interface Props {
  data: StoryData;
  s: StoryStrings;
  figure: string;
}

const W = 800;
const H = 520;
const cardPath = (x: number, y: number, w: number, h: number, cut: number) => `M${x + cut},${y}H${x + w}V${y + h}H${x}V${y + cut}Z`;
const fill = (text: string, vars: Record<string, string | number>) => text.replace(/\{(\w+)\}/g, (_, k) => String(vars[k] ?? `{${k}}`));

// Timeline geometry (steps 1–2).
const TX = (day: number) => 84 + day * 652;
const TY = (hour: number) => 84 + hour * 376;
const TYsplit = (hour: number, owner: boolean) => (owner ? 84 : 300) + hour * 160;

// Sorter geometry (steps 7–8).
const POCKET = (b: number) => (b < 10 ? 60 + b * 62 : 60 + 10 * 62 + 14);
const BASE: Record<string, number> = { F: 252, M: 446 };
const WELL_TOP: Record<string, number> = { F: 52, M: 292 };
const xOf = (v: number) => 57 + v * 620;

// The 80-column row card (steps 4–5), in card units, placed on the stage.
const ROW_SCALE = 0.97;
const ROW_X = (W - CARD_W * ROW_SCALE) / 2;
const ROW_Y = 54;

// Classifier piles (last step).
const PILE_X: Record<string, number> = { F: 96, M: 476 };
const PILE_BASE = 478;
const PILE_COL = 46;
const PILE_ROWS = 56;
const FIGURE_STEP = 8;

/** The female (circle and cross) and male (circle and arrow) glyphs, drawn, never typed. */
function Glyph({ kind, x, y, r, className }: { kind: string; x: number; y: number; r: number; className?: string }) {
  const k = r * 0.71;
  return (
    <g className={`glyph ${className ?? ""}`} transform={`translate(${x} ${y})`}>
      <circle r={r} />
      {kind === "F" ? (
        <path d={`M0,${r}V${r * 2.25}M${-r * 0.55},${r * 1.65}H${r * 0.55}`} />
      ) : (
        <path d={`M${k},${-k}L${r * 1.75},${-r * 1.75}M${r * 0.95},${-r * 1.75}H${r * 1.75}V${-r * 0.95}`} />
      )}
    </g>
  );
}

export default function Story({ data, s, figure }: Props) {
  const [step, setStep] = useState(0);
  const stepsRef = useRef<HTMLOListElement>(null);

  useEffect(() => {
    const items = stepsRef.current?.querySelectorAll<HTMLElement>("[data-step]");
    if (!items) return;
    // The step whose text crosses the reading line drives the stage. On narrow screens the stage
    // is pinned to the top, so the reading line sits in the lower part of the viewport.
    const narrow = window.matchMedia("(max-width: 60rem)").matches;
    const io = new IntersectionObserver(
      (entries) => entries.forEach((e) => e.isIntersecting && setStep(Number((e.target as HTMLElement).dataset.step))),
      { rootMargin: narrow ? "-55% 0px -44% 0px" : "-48% 0px -48% 0px" },
    );
    items.forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, []);

  const vars = {
    total: data.total,
    owner: data.owner,
    written: data.written,
    received: data.received,
    personal: data.personal,
    group: data.group,
    f: data.counts.f,
    m: data.counts.m,
    na: data.counts.na,
    acc: Math.round(data.classifier.accuracy * 100),
    base: Math.round(data.classifier.baseline * 100),
    recall: Math.round(data.classifier.recallM * 100),
    k: data.classifier.features,
    folds: data.classifier.folds,
  };

  // Where every deck card sits in the grid (step 6) and in the sorter (steps 7–8).
  const deck = useMemo(() => {
    const stacks = new Map<string, number>();
    const bins = data.deck.map((c) => (c.v === null ? 10 : Math.min(9, Math.floor(c.v * 10))));
    data.deck.forEach((c, i) => {
      const k = `${c.g}-${bins[i]}`;
      stacks.set(k, (stacks.get(k) ?? 0) + 1);
    });
    const tallest = Math.max(...[...stacks.entries()].map(([, n]) => n));
    const pitch = Math.min(2.6, (BASE.F - WELL_TOP.F - 6) / tallest);
    const seen = new Map<string, number>();
    // In each prediction pile the right guesses go down first, the misses on top where they show.
    const order = data.deck
      .map((_, i) => i)
      .sort((a, b) => Number(data.pred[a] !== data.deck[a].g) - Number(data.pred[b] !== data.deck[b].g) || a - b);
    const pileSlot = new Map<number, number>();
    const pileCount: Record<string, number> = { F: 0, M: 0 };
    order.forEach((i) => pileSlot.set(i, pileCount[data.pred[i]]++));
    const cards = data.deck.map((c, i) => {
      const k = `${c.g}-${bins[i]}`;
      const n = seen.get(k) ?? 0;
      seen.set(k, n + 1);
      const slot = pileSlot.get(i)!;
      return {
        g: c.g,
        miss: data.pred[i] !== c.g,
        grid: { x: 59 + (i % 23) * 30, y: 58 + Math.floor(i / 23) * 26 },
        sort: { x: POCKET(bins[i]) + 4, y: (BASE[c.g] ?? BASE.M) - (n + 1) * pitch },
        pile: { x: PILE_X[data.pred[i]] + Math.floor(slot / PILE_ROWS) * PILE_COL, y: PILE_BASE - ((slot % PILE_ROWS) + 1) * 4.2 },
      };
    });
    const curves = Object.fromEntries(
      Object.entries(data.curves).map(([g, curve]) => {
        const n = data.deck.filter((c) => c.g === g && c.v !== null).length;
        const d = curve.map(([x, y], j) => `${j ? "L" : "M"}${xOf(x).toFixed(1)},${(BASE[g] - y * n * 0.1 * pitch).toFixed(1)}`).join("");
        return [g, d];
      }),
    );
    const misses = (g: string) => data.deck.filter((c, i) => data.pred[i] === g && c.g !== g).length;
    return { cards, curves, pitch, piles: { F: pileCount.F, M: pileCount.M }, misses: { F: misses("F"), M: misses("M") } };
  }, [data]);

  const st = step - 1; // scenes below count from the timeline; step 0 is the profile
  const on = (from: number, to = 99) => st >= from && st <= to;
  const machine = st >= 5;
  const topHits = data.hits;
  const hitPitch = Math.min(17.5, 380 / Math.max(...topHits.map((h) => h.count)));

  return (
    <div className={`story ${machine ? "is-machine" : ""}`} aria-label={s.label} role="region">
      <div className="stage-wrap">
        <div className="stage" aria-hidden="true">
          <p className="readout dots">
            {s.steps[step].code}
            <span>{` / ${COLS}`}</span>
          </p>
          <svg viewBox={`0 0 ${W} ${H}`} className="stage-svg">
            <defs>
              <pattern id="story-digits" x={colX(1) - 4.35} y="0" width="8.7" height={CARD_H} patternUnits="userSpaceOnUse">
                {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((d) => (
                  <text key={d} x="4.35" y={rowY(d as 0) + 2.6} className="digit">
                    {d}
                  </text>
                ))}
              </pattern>
              <g id="col-numbers">
                {Array.from({ length: COLS }, (_, i) => (
                  <text key={i} x={colX(i + 1)} y={rowY(0) + 10.5} className="colnum">
                    {i + 1}
                  </text>
                ))}
                {Array.from({ length: COLS }, (_, i) => (
                  <text key={`b${i}`} x={colX(i + 1)} y={rowY(9) + 10.5} className="colnum">
                    {i + 1}
                  </text>
                ))}
              </g>

              <pattern id="cover-hatch" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <line x1="0" y1="0" x2="0" y2="10" className="hatch" />
              </pattern>
              <clipPath id="cut-left">
                <rect x="0" y="0" width={colX(data.nameCols + 1) + 4.35} height={CARD_H} />
              </clipPath>
              <clipPath id="cut-right">
                <rect x={colX(data.nameCols + 1) + 4.35} y="0" width={CARD_W} height={CARD_H} />
              </clipPath>
            </defs>

            {/* Step 0: the invented profile page, laid out as a 2015 profile was (no brand). */}
            <g className={`layer ${on(-1, 2) ? "on" : ""}`}>
              <path d={cardPath(30, 28, 740, 466, 30)} className="sheet" />
            <g className={`layer profile ${on(-1, -1) ? "on" : ""}`}>
              <rect x="30" y="58" width="740" height="112" className="cover" />
              <rect x="30" y="58" width="740" height="112" fill="url(#cover-hatch)" />
              <text x="752" y="48" className="pf-file dots" textAnchor="end">{`${data.label} · 2015`}</text>
              <circle cx="122" cy="170" r="52" className="avatar" />
              <text x="122" y="184" className="initials" textAnchor="middle">
                {data.owner
                  .split(" ")
                  .map((w) => w[0])
                  .join("")}
              </text>
              <text x="192" y="206" className="pf-name">
                {data.owner}
              </text>
              <text x="194" y="226" className="pf-fake dots">
                {s.fake}
              </text>
              <line x1="50" x2="750" y1="262" y2="262" className="pf-rule" />
              {s.profile.tabs.map((t, i) => (
                <text key={t} x={56 + i * 150} y="254" className={`pf-tab ${i === 0 ? "now" : ""}`}>
                  {i === 2 ? `${t} ${data.friends}` : i === 3 ? `${t} ${data.total}` : t}
                </text>
              ))}
              <text x="56" y="288" className="pf-head">
                {s.profile.about}
              </text>
              <rect x="50" y="298" width="240" height="34" className="pf-label" />
              <text x="60" y="320" className="pf-row">{`${s.profile.gender}: ${data.gender}`}</text>
              <text x="60" y="350" className="pf-note dots">
                {s.profile.label}
              </text>
              <text x="60" y="384" className="pf-row">{`${s.profile.relationship}: —`}</text>
              <text x="60" y="412" className="pf-row">{`${s.profile.friends}: ${data.friends}`}</text>
              <text x="330" y="288" className="pf-head">{`${s.profile.wall} · ${data.posts}`}</text>
              {Array.from({ length: data.posts }, (_, i) => (
                <g key={i} transform={`translate(330 ${302 + i * 25})`}>
                  <rect width="14" height="14" className="pf-dot" />
                  <rect x="22" y="2" width={120 + ((i * 37) % 70)} height="4" className="pf-line" />
                  <rect x="22" y="9" width={70 + ((i * 53) % 60)} height="3" className="pf-line faint" />
                </g>
              ))}
              <text x="580" y="288" className="pf-head">{`${s.profile.messages} · ${data.total}`}</text>
            </g>
              <g className={`layer ${on(0, 1) ? "on" : ""}`}>
                {s.months.map((m, i) => (
                  <text key={i} x={TX((i + 0.5) / 12)} y="60" className="tick">
                    {m}
                  </text>
                ))}
                {[0, 6, 12, 18, 24].map((h) => (
                  <text key={h} x="62" y={TY(h / 24) + 4} className={`tick hour ${st >= 1 ? "hide" : ""}`}>
                    {h}
                  </text>
                ))}
                <line x1="70" x2="752" y1="282" y2="282" className={`divider ${st === 1 ? "show" : ""}`} />
                <text x="752" y="274" className={`band dots ${st === 1 ? "show" : ""}`} textAnchor="end">
                  {`${s.written} · ${data.written}`}
                </text>
                <text x="752" y="482" className={`band dots ${st === 1 ? "show" : ""}`} textAnchor="end">
                  {`${s.received} · ${data.received}`}
                </text>
              </g>
              {data.messages.map((m, i) => {
                const y = st >= 1 ? TYsplit(m.hour, m.owner) : st >= 0 ? TY(m.hour) : 312 + Math.floor(i / 10) * 30;
                const x = st >= 0 ? TX(m.day) : 588 + (i % 10) * 16;
                return (
                  <rect
                    key={i}
                    className={`msg ${m.owner ? "own" : "got"} ${st === 1 ? "split" : ""} ${st >= 2 ? "gone" : ""}`}
                    x={-3.5}
                    y={-7}
                    width="7"
                    height="14"
                    rx="1"
                    style={{ transform: `translate(${x}px, ${y}px)`, transitionDelay: `${(i % 25) * 14}ms` }}
                  />
                );
              })}
              <g className={`layer hits ${on(2, 2) ? "on" : ""}`}>
                {topHits.map((h, i) => (
                  <g key={h.feature} transform={`translate(0 ${86 + i * 52})`}>
                    <text x="318" y="5" className="hit-key" textAnchor="end">
                      {h.feature.replace(/^dict_/, "")}
                    </text>
                    {Array.from({ length: h.count }, (_, k) => (
                      <rect key={k} x={332 + k * hitPitch} y={-8} width="7" height="16" rx="1" className="hole p" style={{ animationDelay: `${i * 60 + k * 22}ms` }} />
                    ))}
                    <text x={346 + h.count * hitPitch} y="5" className="count dots">
                      {h.count}
                    </text>
                  </g>
                ))}
              </g>
            </g>

            {/* Steps 4–5: the 80-column row card, then the name cut off. */}
            <g className={`layer rowcard ${on(3, 4) ? "on" : ""}`} transform={`translate(${ROW_X} ${ROW_Y}) scale(${ROW_SCALE})`}>
              {(["cut-right", "cut-left"] as const).map((clip) => (
                <g key={clip} clipPath={`url(#${clip})`} className={clip === "cut-left" ? `name-piece ${st >= 4 ? "fallen" : ""}` : ""}>
                  <path d={cardPath(0, 0, CARD_W, CARD_H, 22)} className="sheet" />
                  <rect x="0" y={rowY(0) - 9} width={CARD_W} height={rowY(9) - rowY(0) + 18} fill="url(#story-digits)" />
                  <use href="#col-numbers" />
                  {[...data.interp].map((ch, i) => (
                    <text key={i} x={colX(i + 1)} y="11" className="interp">
                      {ch}
                    </text>
                  ))}
                  {data.holes.map((h, i) => (
                    <rect
                      key={i}
                      x={colX(h.col) - HOLE_W / 2}
                      y={rowY(h.row) - HOLE_H / 2}
                      width={HOLE_W}
                      height={HOLE_H}
                      rx="0.8"
                      className="hole p"
                      style={{ animationDelay: `${h.col * 18}ms` }}
                    />
                  ))}
                </g>
              ))}
              <g clipPath="url(#cut-left)" className={`pid-piece ${st >= 4 ? "in" : ""}`}>
                <path d={cardPath(0, 0, colX(data.nameCols + 1) + 4.35, CARD_H, 22)} className="sheet fresh" />
                <rect x="0" y={rowY(0) - 9} width={CARD_W} height={rowY(9) - rowY(0) + 18} fill="url(#story-digits)" />
                <use href="#col-numbers" />
                {[...data.pidInterp].map((ch, i) => (
                  <text key={i} x={colX(i + 1)} y="11" className="interp">
                    {ch}
                  </text>
                ))}
                {data.pidHoles.map((h, i) => (
                  <rect key={i} x={colX(h.col) - HOLE_W / 2} y={rowY(h.row) - HOLE_H / 2} width={HOLE_W} height={HOLE_H} rx="0.8" className="hole p" style={{ animationDelay: `${700 + i * 40}ms` }} />
                ))}
              </g>
              <line x1={colX(data.nameCols + 1) + 4.35} x2={colX(data.nameCols + 1) + 4.35} y1="0" y2={CARD_H} className={`seam ${st >= 4 ? "show" : ""}`} />
            </g>
            {/* Steps 6–8: the synthetic deck, then the sorter. */}
            <g className={`layer deck ${on(5) ? "on" : ""}`}>
              <g className={`layer piles ${on(8) ? "on" : ""}`}>
                {(["F", "M"] as const).map((g) => (
                  <g key={g}>
                    <Glyph kind={g} x={PILE_X[g] + 64} y={112} r={28} />
                    <text x={PILE_X[g] + 130} y="114" className="pile-n dots">{`${deck.piles[g]}`}</text>
                    <text x={PILE_X[g] + 130} y="138" className="pile-miss dots">{`${deck.misses[g]} ${s.wrong}`}</text>
                    <line x1={PILE_X[g] - 6} x2={PILE_X[g] + 6 * PILE_COL} y1={PILE_BASE + 4} y2={PILE_BASE + 4} className="pile-floor" />
                  </g>
                ))}
                <text x="400" y="508" className="axis-name">
                  {s.demoNote}
                </text>
              </g>
              <g className={`layer wells ${on(6, 7) ? "on" : ""}`}>
                {(["F", "M"] as const).map((g) => (
                  <g key={g}>
                    {Array.from({ length: 11 }, (_, b) => (
                      <path key={b} d={`M${POCKET(b)},${WELL_TOP[g]}V${BASE[g]}H${POCKET(b) + 56}V${WELL_TOP[g]}`} className={`well ${b === 10 ? "reject" : ""}`} />
                    ))}
                    <Glyph kind={g} x={POCKET(0) + 14} y={WELL_TOP[g] + 16} r={7} className="small" />
                    <text x={POCKET(0) + 34} y={WELL_TOP[g] + 22} className="row-label dots">
                      {`${g === "F" ? data.counts.f : data.counts.m}`}
                    </text>
                  </g>
                ))}
                {[0, 0.5, 1].map((v) => (
                  <text key={v} x={xOf(v)} y={BASE.M + 20} className="axis-tick">
                    {v}
                  </text>
                ))}
                <text x={xOf(0.5)} y={BASE.M + 50} className="axis-name">
                  {s.pocketsAxis}
                </text>
                <text x={POCKET(10) + 2} y={BASE.M + 20} className="axis-tick" style={{ textAnchor: "start" }}>
                  {s.reject}
                </text>
              </g>
              {deck.cards.map((c, i) => {
                const t =
                  st >= 8
                    ? `translate(${c.pile.x}px, ${c.pile.y}px) scale(${40 / 22}, ${3 / 12})`
                    : st >= 6
                      ? `translate(${c.sort.x}px, ${c.sort.y}px) scale(${48 / 22}, ${(deck.pitch * 0.72) / 12})`
                      : `translate(${c.grid.x}px, ${c.grid.y}px)`;
                return (
                  <path
                    key={i}
                    d={cardPath(0, 0, 22, 12, 5)}
                    className={`mini ${st >= 8 && c.miss ? "miss" : ""}`}
                    style={{ transform: t, transitionDelay: `${(i % 60) * 9 + Math.floor(i / 60) * 30}ms` }}
                  />
                );
              })}
              {Object.entries(deck.curves).map(([g, d]) => (
                <path key={g} d={d} pathLength={1} className={`curve ${st === 7 ? "drawn" : ""}`} />
              ))}
              <text x="742" y="40" className={`deck-note dots ${st === 5 ? "show" : ""}`} textAnchor="end">
                {`367 · ${s.deckNote}`}
              </text>
            </g>
          </svg>
          <div className={`legend ${on(3, 4) ? "on" : ""}`}>
            <dl>
              {data.fields.map((f) => (
                <div key={f.key}>
                  <dt>{f.key}</dt>
                  <dd>{st >= 4 ? f.anon : f.value}</dd>
                </div>
              ))}
            </dl>
            <p className={`field-note dots ${st >= 4 ? "show" : ""}`}>{`${s.cutName} → ${s.pid} ${data.pid} · ${s.ageBand} ${data.ageBand}`}</p>
          </div>
        </div>
      </div>

      <ol className="steps" ref={stepsRef}>
        {s.steps.map((st, i) => (
          <li key={st.code} data-step={i} className={`step ${i === step ? "current" : ""}`}>
            <h3>{st.head}</h3>
            <p>{fill(st.body, vars)}</p>
            {i === 0 && <p className="fake-tag dots">{`fake = true · ${s.fake}`}</p>}
            {i === FIGURE_STEP && (
              <figure className="card then figure-2019">
                <img src={figure} width="575" height="344" alt={s.pocketsAxis} loading="lazy" />
                <figcaption className="dots">{s.figure2019}</figcaption>
              </figure>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
