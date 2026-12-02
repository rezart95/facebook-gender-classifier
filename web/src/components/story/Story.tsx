// The landing story. One sticky stage, twelve scrolled steps: an invented 2015 profile page comes
// apart, its messages are punched onto a card, split by sender, counted into words, punched into a
// row of numbers and stripped of the name; then a synthetic deck of 367 cards is drawn as range rows,
// filed by a sorter into the then-and-now figure, re-read as the two 2019 findings on message length
// and hours, and finally sent by a demo classifier to a female or male pile.
import { useEffect, useMemo, useRef, useState } from "react";
import { CARD_H, CARD_W, COLS, HOLE_H, HOLE_W, colX, rowY } from "../../lib/card";
import Glyph from "../chart/Glyph";
import Tape from "../chart/Tape";
import Profile, { TICK } from "./Profile";
import type { StoryData, StoryStrings } from "./types";
import "./story.css";

interface Props {
  data: StoryData;
  s: StoryStrings;
  lang: string;
  figures: { density: string; hours: string };
  modelHref: string;
}

const W = 800;
const H = 560;
const cardPath = (x: number, y: number, w: number, h: number, cut: number) => `M${x + cut},${y}H${x + w}V${y + h}H${x}V${y + cut}Z`;
const fill = (text: string, vars: Record<string, string | number>) => text.replace(/\{(\w+)\}/g, (_, k) => String(vars[k] ?? `{${k}}`));
const SHEET = cardPath(30, 24, 740, 512, 30);
const GROUPS = ["F", "M"] as const;
type Group = (typeof GROUPS)[number];

// Timeline (steps 1–2): months across, hours of the day down.
const TX = (day: number) => 100 + day * 644;
const TY = (hour: number) => 100 + hour * 372;
const BAND = { own: 100, got: 316, h: 156 };
const TYsplit = (hour: number, owner: boolean) => (owner ? BAND.own : BAND.got) + hour * BAND.h;
const NIGHT = 6 / 24;

// The 80-column row card (steps 4–5), in card units, placed on the stage.
const ROW_SCALE = 0.97;
const ROW_X = (W - CARD_W * ROW_SCALE) / 2;
const ROW_Y = 72;

// Range rows (step 6): one row per card, characters per message on a linear tape.
const ROWS_TOP = 72;
const ROWS_H = 396;
const CHARS_MAX = 130;
const RX = (v: number) => 96 + (Math.min(v, CHARS_MAX) / CHARS_MAX) * 640;

// Sorter (steps 7–8).
const POCKET = (b: number) => (b < 10 ? 60 + b * 62 : 60 + 10 * 62 + 14);
const BASE: Record<string, number> = { F: 268, M: 458 };
const WELL_TOP: Record<string, number> = { F: 70, M: 306 };
const xOf = (v: number) => 57 + v * 620;

// Lengths (step 9): two small range charts, one per quantity, a row per label.
const LEN_X0 = 150;
const LEN_X1 = 730;
const CHARS_TOP = 110;
const AX = (v: number) => LEN_X0 + (Math.min(v, CHARS_TOP) / CHARS_TOP) * (LEN_X1 - LEN_X0);
const BX = (v: number) => LEN_X0 + ((Math.log10(Math.min(Math.max(v, 10), 1e5)) - 1) / 4) * (LEN_X1 - LEN_X0);
const LEN_Y: Record<"chars" | "volume", Record<string, number>> = { chars: { F: 150, M: 196 }, volume: { F: 366, M: 412 } };

// Hours (step 10): 24 columns, share of messages up.
const HX = (h: number) => 84 + h * 27.5;
const SHARE_TOP = 0.08;
const HY = (share: number) => 440 - (share / SHARE_TOP) * 310;

// Classifier piles (last step).
const PILE_X: Record<string, number> = { F: 96, M: 476 };
const PILE_BASE = 462;
const ACC_X = (a: number) => 96 + a * 608;
const PILE_COL = 46;
const PILE_ROWS = 56;

const DENSITY_STEP = 8;
const HOURS_STEP = 10;
const hh = (h: number) => `${String(h % 24 === 0 && h > 0 ? 24 : h).padStart(2, "0")}:00`;

type Pick = { scene: "rows" | "pocket" | "len" | "hour"; i: number; g?: string; q?: "chars" | "volume" };

export default function Story({ data, s, lang, figures, modelHref }: Props) {
  const [step, setStep] = useState(0);
  const [pick, setPick] = useState<Pick | null>(null);
  const [narrow, setNarrow] = useState(false);
  // Device pixels per stage unit, measured once the stage is laid out: the range rows snap to it.
  const [unit, setUnit] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const stepsRef = useRef<HTMLOListElement>(null);

  useEffect(() => {
    const items = stepsRef.current?.querySelectorAll<HTMLElement>("[data-step]");
    if (!items) return;
    // The step whose text crosses the reading line drives the stage. On narrow screens the stage
    // is pinned to the top, so the reading line sits in the lower part of the viewport.
    const narrow = window.matchMedia("(max-width: 60rem)").matches;
    setNarrow(narrow);
    const io = new IntersectionObserver(
      (entries) => entries.forEach((e) => e.isIntersecting && setStep(Number((e.target as HTMLElement).dataset.step))),
      { rootMargin: narrow ? "-55% 0px -44% 0px" : "-48% 0px -48% 0px" },
    );
    items.forEach((el) => io.observe(el));
    return () => io.disconnect();
  }, []);
  useEffect(() => setPick(null), [step]);
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const measure = () => setUnit((svg.getBoundingClientRect().width / W) * window.devicePixelRatio);
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(svg);
    return () => ro.disconnect();
  }, []);

  const nf = useMemo(() => new Intl.NumberFormat(lang, { maximumFractionDigits: 0 }), [lang]);
  const nf1 = useMemo(() => new Intl.NumberFormat(lang, { minimumFractionDigits: 1, maximumFractionDigits: 1 }), [lang]);
  const pct = (v: number) => nf.format(Math.round(v * 100));

  const vars = {
    total: data.total,
    owner: data.owner,
    written: data.written,
    received: data.received,
    personal: data.personal,
    group: data.group,
    f: data.counts.f,
    m: data.counts.m,
    fAll: data.deck.filter((c) => c.g === "F").length,
    mAll: data.deck.filter((c) => c.g === "M").length,
    na: data.counts.na,
    acc: Math.round(data.classifier.accuracy * 100),
    base: Math.round(data.classifier.baseline * 100),
    recall: Math.round(data.classifier.recallM * 100),
    k: data.classifier.features,
    folds: data.classifier.folds,
  };

  // Where every deck card sits in each scene.
  const deck = useMemo(() => {
    const bins = data.deck.map((c) => (c.v === null ? 10 : Math.min(9, Math.floor(c.v * 10))));
    const stacks = new Map<string, number>();
    data.deck.forEach((c, i) => {
      const k = `${c.g}-${bins[i]}`;
      stacks.set(k, (stacks.get(k) ?? 0) + 1);
    });
    const tallest = Math.max(...stacks.values());
    const pitch = Math.min(2.6, (BASE.F - WELL_TOP.F - 6) / tallest);

    // Range rows: cards with messages, shortest median message at the top.
    const withRows = data.deck.map((_, i) => i).filter((i) => data.deck[i].med !== null);
    const order = [...withRows].sort((a, b) => data.deck[a].med! - data.deck[b].med! || data.deck[a].q3! - data.deck[b].q3! || a - b);
    const rank = new Map(order.map((i, r) => [i, r]));
    // One row per card. Where a whole number of device pixels per row still fills most of the
    // height, the pitch snaps to it, so every row is a crisp line and none blurs into its neighbour.
    const free = ROWS_H / order.length;
    const whole = unit ? Math.floor(free * unit) / unit : 0;
    const rowPitch = whole >= free * 0.8 ? whole : free;
    const rowsTop = ROWS_TOP + ROWS_H - order.length * rowPitch;

    // In each prediction pile the right guesses go down first, the misses on top where they show.
    const byMiss = data.deck
      .map((_, i) => i)
      .sort((a, b) => Number(data.pred[a] !== data.deck[a].g) - Number(data.pred[b] !== data.deck[b].g) || a - b);
    const pileSlot = new Map<number, number>();
    const pileCount: Record<string, number> = { F: 0, M: 0 };
    byMiss.forEach((i) => pileSlot.set(i, pileCount[data.pred[i]]++));

    const seen = new Map<string, number>();
    let parked = 0;
    const cards = data.deck.map((c, i) => {
      const k = `${c.g}-${bins[i]}`;
      const n = seen.get(k) ?? 0;
      seen.set(k, n + 1);
      const slot = pileSlot.get(i)!;
      const r = rank.get(i);
      return {
        ...c,
        rank: r,
        miss: data.pred[i] !== c.g,
        row: r === undefined ? { x: 664 + parked++ * 27, y: 513, w: 22, h: 12 } : { x: RX(c.q1!), y: rowsTop + r * rowPitch, w: Math.max(2, RX(c.q3!) - RX(c.q1!)), h: rowPitch },
        sort: { x: POCKET(bins[i]) + 4, y: (BASE[c.g] ?? BASE.M) - (n + 1) * pitch },
        rug: c.mean === null ? null : { x: AX(c.mean), y: LEN_Y.chars[c.g] + 6 },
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
    const pockets = (g: string) => Array.from({ length: 11 }, (_, b) => stacks.get(`${g}-${b}`) ?? 0);
    return {
      cards,
      curves,
      pitch,
      order,
      rowPitch,
      rowsTop,
      snapped: rowPitch === whole,
      piles: { F: pileCount.F, M: pileCount.M },
      misses: { F: misses("F"), M: misses("M") },
      pockets: { F: pockets("F"), M: pockets("M") },
    };
  }, [data, unit]);

  const st = step - 1; // scenes below count from the timeline; step 0 is the profile
  const on = (from: number, to = from) => st >= from && st <= to;
  const machine = st >= 5;
  const hitPitch = Math.min(17.5, 380 / Math.max(...data.hits.map((h) => h.count)));

  // The card the rows scene reads out: the one under the pointer, or the deck's middle card.
  const shown = pick?.scene === "rows" ? pick.i : deck.order[Math.floor(deck.order.length / 2)];
  const card = deck.cards[shown];
  const readout =
    pick?.scene === "pocket"
      ? fill(s.pocketReadout, { g: pick.g!, from: pick.i * 10, to: pick.i * 10 + 10, n: deck.pockets[pick.g as Group][pick.i] })
      : pick?.scene === "len"
        ? (() => {
            const q = data.lengths[pick.g!][pick.q!];
            const f = pick.q === "chars" ? nf1.format : nf.format;
            return fill(s.lengths.readout, { g: pick.g!, n: q.n, med: f(q.med), lo: f(q.q1), hi: f(q.q3) });
          })()
        : pick?.scene === "hour"
          ? fill(s.hours.readout, { from: hh(pick.i), to: hh(pick.i + 1), f: nf1.format(data.hours.F[pick.i] * 100), m: nf1.format(data.hours.M[pick.i] * 100) })
          : "";

  const miniStyle = (c: (typeof deck.cards)[number], i: number) => {
    const late = `${(i % 60) * 9 + Math.floor(i / 60) * 30}ms`;
    if (st >= 10) return { transform: `translate(${c.pile.x}px, ${c.pile.y}px) scale(${40 / 22}, ${3 / 12})`, transitionDelay: late };
    if (st >= 8) {
      const at = c.rug ?? { x: c.sort.x, y: c.sort.y };
      return { transform: `translate(${at.x}px, ${at.y}px) scale(${1.3 / 22}, ${10 / 12})`, opacity: st === 8 && c.rug ? 0.42 : 0, transitionDelay: late };
    }
    if (st >= 6) return { transform: `translate(${c.sort.x}px, ${c.sort.y}px) scale(${48 / 22}, ${(deck.pitch * 0.72) / 12})`, transitionDelay: late };
    // Rows draw in one after another, top to bottom; before the scene they wait folded at their left end.
    const open = st === 5 ? 1 : 0.001;
    return {
      transform: `translate(${c.row.x}px, ${c.row.y}px) scale(${(c.row.w / 22) * open}, ${c.row.h / 12})`,
      transitionDelay: `${(c.rank ?? deck.order.length) * 3}ms`,
    };
  };

  const pickRow = (e: React.PointerEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const r = Math.min(deck.order.length - 1, Math.max(0, Math.floor(((e.clientY - box.top) / box.height) * deck.order.length)));
    const i = deck.order[r];
    if (pick?.scene !== "rows" || pick.i !== i) setPick({ scene: "rows", i });
  };

  const scene = st === 5 ? "rows" : st <= 7 ? "sorter" : st === 8 ? "lengths" : st === 9 ? "hours" : "piles";

  return (
    <div className={`story ${machine ? "is-machine" : ""}`} aria-label={s.label} role="region">
      <div className="stage-wrap">
        <div className="stage" aria-hidden="true">
          <p className="readout dots">
            {s.steps[step].code}
            <span>{` / ${COLS}`}</span>
          </p>
          <svg viewBox={narrow && step === 0 ? "30 24 440 308" : `0 0 ${W} ${H}`} className="stage-svg" ref={svgRef}>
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
              <pattern id="cover-hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <line x1="0" y1="0" x2="0" y2="9" className="hatch" />
              </pattern>
              <pattern id="night-hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <line x1="0" y1="0" x2="0" y2="7" className="hatch night" />
              </pattern>
              <clipPath id="cut-left">
                <rect x="0" y="0" width={colX(data.nameCols + 1) + 4.35} height={CARD_H} />
              </clipPath>
              <clipPath id="cut-right">
                <rect x={colX(data.nameCols + 1) + 4.35} y="0" width={CARD_W} height={CARD_H} />
              </clipPath>
            </defs>

            {/* Steps 0–3 share one sheet of card. */}
            <g className={`layer ${on(-1, 2) ? "on" : ""}`}>
              {/* On a narrow screen the compact profile is its own smaller sheet, filling the stage. */}
              <path d={narrow && step === 0 ? cardPath(30, 24, 440, 308, 26) : SHEET} className="sheet" />

              <g className={`layer profile ${on(-1) ? "on" : ""}`}>
                <Profile data={data} s={s} lang={lang} compact={narrow} />
              </g>

              {/* Steps 1–2: the messages by month and hour, then split by who wrote them. */}
              <g className={`layer timeline ${on(0, 1) ? "on" : ""} ${st === 1 ? "is-split" : ""}`}>
                <g className="tl-full">
                  <rect x={TX(0)} y={TY(0)} width={TX(1) - TX(0)} height={TY(NIGHT) - TY(0)} fill="url(#night-hatch)" />
                  <text x={TX(0) - 8} y={TY(NIGHT / 2) + 4} className="ct tick hour night-label">{s.night}</text>
                  {[0, 6, 12, 18, 24].map((h) => (
                    <g key={h}>
                      <line x1={TX(0)} x2={TX(1)} y1={TY(h / 24)} y2={TY(h / 24)} className="grid" />
                      <text x={TX(0) - 8} y={TY(h / 24) + 4} className="ct tick hour">{hh(h)}</text>
                    </g>
                  ))}
                </g>
                <g className="tl-split">
                  {([BAND.own, BAND.got] as const).map((y) => (
                    <g key={y}>
                      <rect x={TX(0)} y={y} width={TX(1) - TX(0)} height={BAND.h * NIGHT} fill="url(#night-hatch)" />
                      {[0, 12, 24].map((h) => (
                        <g key={h}>
                          <line x1={TX(0)} x2={TX(1)} y1={y + (h / 24) * BAND.h} y2={y + (h / 24) * BAND.h} className="grid" />
                          <text x={TX(0) - 8} y={y + (h / 24) * BAND.h + 4} className="ct tick hour">{hh(h)}</text>
                        </g>
                      ))}
                    </g>
                  ))}
                  <text x={TX(1)} y={BAND.own + BAND.h + 20} className="ct band dots" textAnchor="end">{`${s.written} · ${data.written}`}</text>
                  <text x={TX(1)} y={BAND.got + BAND.h + 20} className="ct band dots" textAnchor="end">{`${s.received} · ${data.received}`}</text>
                </g>
                {s.months.map((m, i) => (
                  <g key={m}>
                    <line x1={TX(i / 12)} x2={TX(i / 12)} y1={TY(0) - 10} y2={TY(0) - 4} className="grid solid" />
                    <text x={TX((i + 0.5) / 12)} y={TY(0) - 12} className="ct tick">{m}</text>
                  </g>
                ))}
                <line x1={TX(1)} x2={TX(1)} y1={TY(0) - 10} y2={TY(0) - 4} className="grid solid" />
                <text x={TX(0.5)} y="62" className="ct axis-title">{s.axisMonth}</text>
                <text x="48" y={TY(0.5)} className="ct axis-title" transform={`rotate(-90 48 ${TY(0.5)})`}>{s.axisHour}</text>
              </g>

              {data.messages.map((m, i) => {
                const home = TICK(m.thread, m.k, narrow);
                const at = st >= 1 ? { x: TX(m.day), y: TYsplit(m.hour, m.owner) } : st >= 0 ? { x: TX(m.day), y: TY(m.hour) } : home;
                return (
                  <rect
                    key={i}
                    className={`msg ${m.owner ? "own" : "got"} ${st === 1 ? "split" : ""} ${st >= 2 ? "gone" : ""}`}
                    x={-3.5}
                    y={-7}
                    width="7"
                    height="14"
                    rx="1"
                    style={{ transform: `translate(${at.x}px, ${at.y}px) scale(${st >= 0 ? 1 : 0.6})`, transitionDelay: `${(i % 25) * 14}ms` }}
                  />
                );
              })}

              {/* Step 3: the dictionary's most frequent hits, a hole each. */}
              <g className={`layer hits ${on(2) ? "on" : ""}`}>
                <text x="60" y="70" className="ct hits-title">{fill(s.hits.title, { total: data.total })}</text>
                {data.hits.map((h, i) => {
                  const [, who, where, pattern] = /^dict_(owner|others)_(personal|group)_(.+)$/.exec(h.feature) ?? [];
                  const known = (s.hits.patterns as Record<string, string>)[pattern];
                  return (
                  <g key={h.feature} transform={`translate(0 ${110 + i * 51})`}>
                    <text x="318" y="-1" className="ct hit-name" textAnchor="end">
                      {known ?? fill(s.hits.pattern, { p: pattern ?? h.feature })}
                    </text>
                    <text x="318" y="13" className="ct hit-sub" textAnchor="end">
                      {`${s.hits.who[who as "owner"]} · ${s.hits.where[where as "personal"]}`}
                    </text>
                    {Array.from({ length: h.count }, (_, k) => (
                      <rect key={k} x={332 + k * hitPitch} y={-8} width="7" height="16" rx="1" className="hole p" style={{ animationDelay: `${i * 60 + k * 22}ms` }} />
                    ))}
                    <text x={346 + h.count * hitPitch} y="5" className="ct count dots">
                      {h.count}
                    </text>
                  </g>
                  );
                })}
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
                  <text x={colX(1) - 4} y="309" className="field-name">{s.rowcard.name}</text>
                  {data.fields.map((f, j) => {
                    const x = colX(data.nameCols + 1 + j * 5) - 4.35;
                    return (
                      <g key={f.key}>
                        <line x1={x} x2={x} y1="16" y2="314" className="field-rule" />
                        <text x={x + 21.75} y="309" className="field-name num">{j + 1}</text>
                      </g>
                    );
                  })}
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
                <text x={colX(1) - 4} y="309" className="field-name">{s.rowcard.pid}</text>
                {data.pidHoles.map((h, i) => (
                  <rect key={i} x={colX(h.col) - HOLE_W / 2} y={rowY(h.row) - HOLE_H / 2} width={HOLE_W} height={HOLE_H} rx="0.8" className="hole p" style={{ animationDelay: `${700 + i * 40}ms` }} />
                ))}
              </g>
              <line x1={colX(data.nameCols + 1) + 4.35} x2={colX(data.nameCols + 1) + 4.35} y1="0" y2={CARD_H} className={`seam ${st >= 4 ? "show" : ""}`} />
            </g>

            {/* Steps 6–12: the synthetic deck on the machine bed. */}
            <g className={`layer deck scene-${scene} ${deck.snapped ? "rows-snapped" : ""} ${st >= 5 ? "on" : ""}`}>
              {/* Step 6: one row per card. */}
              <g className={`layer rows ${on(5) ? "on" : ""}`}>
                <path d={`M${RX(data.deckMedians.q1)},62V55H${RX(data.deckMedians.q3)}V62`} className="bracket" />
                <text x={RX(data.deckMedians.q3) + 10} y="60" className="ct note">
                  {fill(s.rows.takeaway, { lo: nf.format(data.deckMedians.q1), hi: nf.format(data.deckMedians.q3) })}
                </text>
                <Tape
                  x0={RX(0)}
                  x1={RX(CHARS_MAX)}
                  y={478}
                  ticks={Array.from({ length: CHARS_MAX / 5 + 1 }, (_, i) => ({ x: RX(i * 5), label: i % 5 === 0 ? String(i * 5) : undefined }))}
                  title={s.rows.axis}
                />
                {data.counts.na > 0 && (
                  <text x="740" y="541" className="ct note parked" textAnchor="end">
                    {fill(s.rows.none, { n: data.counts.na })}
                  </text>
                )}
              </g>

              {/* Step 12: the two piles the demo classifier makes. */}
              <g className={`layer piles ${st >= 10 ? "on" : ""}`}>
                {GROUPS.map((g) => (
                  <g key={g}>
                    <Glyph kind={g} x={PILE_X[g] + 64} y={122} r={26} className="big" />
                    <text x={PILE_X[g] + 126} y="124" className="ct pile-n dots">{`${deck.piles[g]}`}</text>
                    <text x={PILE_X[g] + 126} y="146" className="ct pile-miss dots">{`${deck.misses[g]} ${s.wrong}`}</text>
                    <line x1={PILE_X[g] - 6} x2={PILE_X[g] + 6 * PILE_COL} y1={PILE_BASE + 4} y2={PILE_BASE + 4} className="pile-floor" />
                  </g>
                ))}
                <Tape x0={ACC_X(0)} x1={ACC_X(1)} y={488} h={11} ticks={Array.from({ length: 21 }, (_, i) => ({ x: ACC_X(i / 20), label: i % 4 === 0 ? `${i * 5}%` : undefined }))} title={s.piles.axis} />
                <line x1={ACC_X(data.classifier.accuracy)} x2={ACC_X(data.classifier.accuracy)} y1="474" y2="499" className="acc-mark" />
                <text x={ACC_X(data.classifier.accuracy) - 6} y="483" className="ct acc-label dots" textAnchor="end">{fill(s.piles.model, { acc: vars.acc })}</text>
                <line x1={ACC_X(data.classifier.baseline)} x2={ACC_X(data.classifier.baseline)} y1="474" y2="499" className="acc-mark base" />
                <text x={ACC_X(data.classifier.baseline) + 6} y="483" className="ct acc-label dots">{fill(s.piles.base, { base: vars.base })}</text>
              </g>

              {/* Steps 7–8: pockets by the share of female-name contacts. */}
              <g className={`layer wells ${on(6, 7) ? "on" : ""}`}>
                {GROUPS.map((g) => (
                  <g key={g}>
                    {Array.from({ length: 11 }, (_, b) => (
                      <path key={b} d={`M${POCKET(b)},${WELL_TOP[g]}V${BASE[g]}H${POCKET(b) + 56}V${WELL_TOP[g]}`} className={`well ${b === 10 ? "reject" : ""} ${pick?.scene === "pocket" && pick.g === g && pick.i === b ? "picked" : ""}`} />
                    ))}
                    <Glyph kind={g} x={POCKET(0) + 14} y={WELL_TOP[g] + 14} r={7} />
                    <text x={POCKET(0) + 34} y={WELL_TOP[g] + 20} className="ct row-label dots">
                      {`${g === "F" ? vars.fAll : vars.mAll} · ${s.median} ${pct(data.shareMedian[g])}%`}
                    </text>
                    {Array.from({ length: 10 }, (_, b) => (
                      <rect
                        key={b}
                        x={POCKET(b)}
                        y={WELL_TOP[g]}
                        width="62"
                        height={BASE[g] - WELL_TOP[g]}
                        className="hit"
                        onPointerEnter={() => setPick({ scene: "pocket", i: b, g })}
                        onPointerLeave={() => setPick(null)}
                      />
                    ))}
                  </g>
                ))}
                <Tape
                  x0={xOf(0)}
                  x1={xOf(1)}
                  y={BASE.M + 10}
                  ticks={Array.from({ length: 21 }, (_, i) => ({ x: xOf(i / 20), label: i % 4 === 0 ? `${i * 5}%` : undefined }))}
                  title={s.pocketsAxis}
                />
                <text x={POCKET(10) + 28} y={WELL_TOP.F - 8} className="ct tape-label reject-label">
                  {s.reject}
                </text>
              </g>

              {/* Step 9: what 2019 found about message length and volume, redrawn on the deck. */}
              <g className={`layer lengths ${on(8) ? "on" : ""}`}>
                {(["chars", "volume"] as const).map((q) => {
                  const X = q === "chars" ? AX : BX;
                  const top = LEN_Y[q].F - 46;
                  return (
                    <g key={q}>
                      <text x={LEN_X0} y={top + 12} className="ct len-title">{q === "chars" ? s.lengths.chars : s.lengths.volume}</text>
                      <text x={LEN_X1} y={top + 12} className="ct then-note dots" textAnchor="end">{q === "chars" ? s.lengths.charsThen : s.lengths.volumeThen}</text>
                      {GROUPS.map((g) => {
                        const y = LEN_Y[q][g];
                        const by = y - 3; // the bar's centre line; the cards sit under it as ticks
                        const k = data.lengths[g][q];
                        const picked = pick?.scene === "len" && pick.g === g && pick.q === q;
                        return (
                          <g key={g} className={picked ? "picked" : ""}>
                            <Glyph kind={g} x={LEN_X0 - 40} y={g === "F" ? y - 2 : y + 4} r={7} />
                            {q === "volume" &&
                              data.deck.map((c, i) => c.g === g && c.n !== null && c.n > 0 && <rect key={i} x={BX(c.n) - 0.65} y={y + 6} width="1.3" height="10" className="rug" />)}
                            <rect x={X(k.q1)} y={by - 5} width={X(k.q3) - X(k.q1)} height="10" className="iqr" />
                            <path d={`M${X(k.med) - 4},${by - 5}L${X(k.med)},${by - 0.5}L${X(k.med) + 4},${by - 5}Z M${X(k.med) - 4},${by + 5}L${X(k.med)},${by + 0.5}L${X(k.med) + 4},${by + 5}Z`} className="notch" />
                            <text x={X(k.med)} y={by - 11} className="ct len-n dots">{q === "chars" ? nf1.format(k.med) : nf.format(k.med)}</text>
                            <rect
                              x={LEN_X0 - 56}
                              y={y - 22}
                              width={LEN_X1 - LEN_X0 + 80}
                              height="44"
                              className="hit"
                              onPointerEnter={() => setPick({ scene: "len", i: 0, g, q })}
                              onPointerLeave={() => setPick(null)}
                            />
                          </g>
                        );
                      })}
                      {q === "chars" ? (
                        <Tape x0={LEN_X0} x1={LEN_X1} y={LEN_Y.chars.M + 26} ticks={Array.from({ length: CHARS_TOP / 5 + 1 }, (_, i) => ({ x: AX(i * 5), label: i % 4 === 0 ? String(i * 5) : undefined }))} />
                      ) : (
                        <Tape
                          x0={LEN_X0}
                          x1={LEN_X1}
                          y={LEN_Y.volume.M + 26}
                          ticks={[1, 2, 3, 4].flatMap((e) => [1, 2, 3, 4, 5, 6, 7, 8, 9].map((d) => ({ x: BX(d * 10 ** e), label: d === 1 ? nf.format(10 ** e) : undefined }))).concat([{ x: BX(1e5), label: nf.format(1e5) }])}
                        />
                      )}
                    </g>
                  );
                })}
              </g>

              {/* Step 10: the day, hour by hour. Filled marks are F, outlined marks are M. */}
              <g className={`layer hours ${on(9) ? "on" : ""}`}>
                <rect x={HX(0)} y={HY(SHARE_TOP)} width={HX(6) - HX(0)} height={HY(0) - HY(SHARE_TOP)} fill="url(#night-hatch)" />
                <text x={HX(0) + 6} y={HY(SHARE_TOP) + 14} className="ct night-label dots">{s.night}</text>
                {[0.02, 0.04, 0.06, 0.08].map((v) => (
                  <g key={v}>
                    <line x1={HX(0)} x2={HX(24)} y1={HY(v)} y2={HY(v)} className="grid" />
                    <text x={HX(0) - 8} y={HY(v) + 4} className="ct tick hour">{`${pct(v)}%`}</text>
                  </g>
                ))}
                <text x={HX(0)} y="92" className="ct len-title">{s.hours.title}</text>
                <g className="hours-key">
                  <Glyph kind="F" x={HX(24) - 118} y={86} r={6} />
                  <rect x={HX(24) - 104} y={80} width="7" height="12" className="hmark f" />
                  <Glyph kind="M" x={HX(24) - 52} y={90} r={6} />
                  <rect x={HX(24) - 34} y={80} width="7" height="12" className="hmark m" />
                </g>
                {GROUPS.map((g) => (
                  <path key={g} d={data.hours[g].map((v, h) => `${h ? "L" : "M"}${(HX(h + 0.5) + (g === "F" ? -5 : 5)).toFixed(1)},${HY(v).toFixed(1)}`).join("")} className={`hline ${g === "F" ? "f" : "m"}`} />
                ))}
                {Array.from({ length: 24 }, (_, h) => (
                  <g key={h} className={pick?.scene === "hour" && pick.i === h ? "picked" : ""}>
                    <rect x={HX(h)} y={HY(SHARE_TOP)} width="27.5" height={HY(0) - HY(SHARE_TOP)} className="hcol" />
                    <rect x={HX(h + 0.5) - 8.5} y={HY(data.hours.F[h]) - 6} width="7" height="12" className="hmark f" style={{ animationDelay: `${h * 30}ms` }} />
                    <rect x={HX(h + 0.5) + 1.5} y={HY(data.hours.M[h]) - 6} width="7" height="12" className="hmark m" style={{ animationDelay: `${h * 30 + 15}ms` }} />
                    <rect x={HX(h)} y={HY(SHARE_TOP)} width="27.5" height={HY(0) - HY(SHARE_TOP) + 30} className="hit" onPointerEnter={() => setPick({ scene: "hour", i: h })} onPointerLeave={() => setPick(null)} />
                  </g>
                ))}
                <path d={`M${HX(23)},${HY(0.066)}v-7H${HX(24)}v7`} className="bracket" />
                <path d={`M${HX(0)},${HY(0.046)}v-7H${HX(2)}v7`} className="bracket" />
                <Glyph kind="M" x={HX(2) + 16} y={HY(0.046) - 8} r={5} />
                <text x={HX(2) + 30} y={HY(0.046) - 6} className="ct note">{s.hours.higher}</text>
                <Tape x0={HX(0)} x1={HX(24)} y={448} ticks={Array.from({ length: 25 }, (_, h) => ({ x: HX(h), label: h % 6 === 0 ? hh(h) : undefined }))} title={s.axisHour} />
              </g>

              {deck.cards.map((c, i) => (
                <path key={i} d={cardPath(0, 0, 22, 12, 5)} className={`mini ${st >= 10 && c.miss ? "miss" : ""} ${c.rank === undefined ? "blank" : c.rank % 2 ? "alt" : ""}`} style={miniStyle(c, i)} />
              ))}
              <g className={`layer medians ${on(5) ? "on" : ""}`}>
                {deck.cards.map((c, i) => c.rank !== undefined && <rect key={i} x={RX(c.med!) - 1.1} y={c.row.y} width="2.2" height={deck.rowPitch} className="row-hole" />)}
              </g>

              {/* The group medians, dashed as in the 2019 figure, drawn over the stacks. */}
              <g className={`layer ${on(6, 7) ? "on" : ""}`}>
                {GROUPS.map((g) => (
                  <line key={g} x1={xOf(data.shareMedian[g])} x2={xOf(data.shareMedian[g])} y1={WELL_TOP[g] + 30} y2={BASE[g]} className="median-line" />
                ))}
              </g>

              {/* The picked row, lifted out of the deck as a card with its numbers on it. */}
              <g className={`layer rows-pick ${on(5) ? "on" : ""}`}>
                {card.rank !== undefined && (
                  <>
                    <rect x="60" y={card.row.y - 5} width="690" height="11" className="row-part" />
                    <rect x={card.row.x} y={card.row.y - 2.5} width={card.row.w} height="6" className="row-picked" />
                    <rect x={RX(card.med!) - 1.5} y={card.row.y - 2.5} width="3" height="6" className="row-hole" />
                    <line x1={RX(card.med!)} x2={RX(card.med!)} y1={card.row.y + 4} y2={478} className="lead" />
                    <g transform="translate(754 78)">
                      <g className="pull" transform="translate(-246 0)">
                      <path d={cardPath(0, 0, 246, 104, 12)} className="sheet pulled" />
                      <text x="18" y="21" className="ct pull-id dots">{`${s.rows.card} ${card.id} · ${s.rows.label} ${card.g}`}</text>
                      {(
                        [
                          [s.rows.typical, `${nf.format(card.med!)} ${s.rows.chars}`],
                          [s.rows.half, `${nf.format(card.q1!)}–${nf.format(card.q3!)}`],
                          [s.rows.messages, nf.format(card.n!)],
                          [s.rows.contacts, `${pct(card.v!)}%`],
                        ] as const
                      ).map(([k, v], j) => (
                        <g key={k} transform={`translate(0 ${40 + j * 17})`}>
                          <text x="14" className="ct pull-k">{k}</text>
                          <text x="232" className="ct pull-v" textAnchor="end">{v}</text>
                        </g>
                      ))}
                      </g>
                    </g>
                  </>
                )}
                <rect x="60" y={deck.rowsTop} width="690" height={deck.order.length * deck.rowPitch} className="hit" onPointerMove={pickRow} onPointerDown={pickRow} onPointerLeave={() => setPick(null)} />
              </g>

              {Object.entries(deck.curves).map(([g, d]) => (
                <path key={g} d={d} pathLength={1} className={`curve ${st === 7 ? "drawn" : ""}`} />
              ))}

              <text x="44" y="549" className="ct deck-note dots">{st >= 10 ? s.demoNote : s.deckLabel}</text>
              <text x="756" y="549" className="ct deck-readout dots" textAnchor="end">{readout}</text>
            </g>
          </svg>
          <div className={`legend ${on(3, 4) ? "on" : ""}`}>
            <dl>
              {data.fields.map((f) => (
                <div key={f.key}>
                  <dt>
                    <span className="num dots">{data.fields.indexOf(f) + 1}</span>
                    {f.key}
                  </dt>
                  <dd>{st >= 4 ? f.anon : f.value}</dd>
                </div>
              ))}
            </dl>
            <p className={`field-note dots ${st >= 4 ? "show" : ""}`}>{`${s.cutName} · ${s.pid} ${data.pid} · ${s.ageBand} ${data.ageBand}`}</p>
          </div>
        </div>
      </div>

      <ol className="steps" ref={stepsRef}>
        {s.steps.map((item, i) => (
          <li key={item.code} data-step={i} className={`step ${i === step ? "current" : ""}`}>
            <h3>{item.head}</h3>
            <p>{fill(item.body, vars)}</p>
            {i === DENSITY_STEP && (
              <figure className="card then figure-2019">
                <img src={figures.density} width="575" height="344" alt={s.pocketsAxis} loading="lazy" />
                <figcaption className="dots">{s.figure2019}</figcaption>
              </figure>
            )}
            {i === HOURS_STEP && (
              <figure className="card then figure-2019">
                <img src={figures.hours} width="573" height="353" alt={s.figureHoursAlt} loading="lazy" />
                <figcaption className="dots">{s.figure2019}</figcaption>
              </figure>
            )}
            {i === s.steps.length - 1 && (
              <p className="step-link">
                <a href={modelHref}>{s.modelLink}</a>
              </p>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
