// The extraction demo: six stages of the real pipeline, recorded on an invented profile.
// The printout accumulates; the panel beside it shows the current stage's explanation and visual,
// so everything about one stage is on screen together.
import { useCallback, useEffect, useRef, useState } from "react";
import { chunks } from "./chunks";
import HitsPlot from "./HitsPlot";
import MessagePlot from "./MessagePlot";
import PageView from "./PageView";
import RowTable from "./RowTable";
import type { DemoData, DemoStrings } from "./types";
import "./demo.css";

interface Props {
  data: DemoData;
  s: DemoStrings;
  locale: string;
}

const LAST = 5;
const STEP_MS = 3200;
/** Which visual each stage shows; neighbours that share one morph instead of redrawing. */
const VISUAL = ["page", "plot", "plot", "hits", "row", "row"] as const;

export default function ExtractionDemo({ data, s, locale }: Props) {
  const [stage, setStage] = useState(0);
  const [playing, setPlaying] = useState(false);
  const consoleBox = useRef<HTMLDivElement>(null);
  const all = chunks(data);
  const go = useCallback((n: number) => setStage(Math.max(0, Math.min(LAST, n))), []);

  useEffect(() => {
    if (!playing) return;
    if (stage >= LAST) return setPlaying(false);
    const id = window.setTimeout(() => go(stage + 1), STEP_MS);
    return () => window.clearTimeout(id);
  }, [playing, stage, go]);

  useEffect(() => {
    // Snap the console so the current chunk starts on a whole line at the top.
    const box = consoleBox.current;
    const current = box?.querySelector<HTMLElement>(".chunk.current");
    if (box && current) box.scrollTo({ top: Math.max(0, box.scrollTop + current.getBoundingClientRect().top - box.getBoundingClientRect().top - 12) });
  }, [stage]);

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowRight") go(stage + 1);
    else if (e.key === "ArrowLeft") go(stage - 1);
    else return;
    e.preventDefault();
  };

  const visual = VISUAL[stage];
  const ownerLabel = `${data.owner} (${s.fake})`;

  return (
    <div className="demo" onKeyDown={onKey}>
      <div className="demo-controls" role="toolbar" aria-label={s.controls.stage}>
        <button type="button" onClick={() => go(stage - 1)} disabled={stage === 0}>{s.controls.prev}</button>
        <button type="button" className="play" onClick={() => (stage >= LAST ? (go(0), setPlaying(true)) : setPlaying(!playing))} aria-pressed={playing}>
          {stage >= LAST ? s.controls.restart : playing ? s.controls.pause : s.controls.play}
        </button>
        <button type="button" onClick={() => go(stage + 1)} disabled={stage === LAST}>{s.controls.next}</button>
        <span className="demo-pos mono" aria-live="polite">{`${s.controls.stage} ${stage + 1}/6 · ${s.stages[stage].title}`}</span>
      </div>

      <div className="demo-body">
        <ol className="stage-margin" aria-label={s.controls.stage}>
          {s.stages.map((st, i) => (
            <li key={st.title}>
              <button type="button" className={i === stage ? "now" : i < stage ? "done" : ""} aria-current={i === stage ? "step" : undefined} onClick={() => go(i)}>
                <span className="mono">{i + 1}</span> {st.title}
              </button>
            </li>
          ))}
        </ol>

        <div className="console demo-console" tabIndex={0} aria-label={s.printout} ref={consoleBox}>
          {all.slice(0, stage + 1).map((c, i) => (
            <div key={i} className={`chunk ${i === stage ? "current" : ""}`}>
              <div><span className="prompt">&gt;&gt;&gt; </span>{c.call}</div>
              {c.output.map((line, j) => <div key={j} className="out">{line}</div>)}
            </div>
          ))}
        </div>

        <div className="demo-view">
          <p className="stage-note">{s.stages[stage].body}</p>
          <div className="visual" key={visual} data-visual={visual}>
            {visual === "page" && <PageView page={data.page} messages={data.messages} more={s.more.replace("{n}", String(data.total - 6))} />}
            {visual === "plot" && <MessagePlot messages={data.messages} owner={data.owner} ownerLabel={ownerLabel} showOwner={stage >= 2} s={s} locale={locale} />}
            {visual === "hits" && <HitsPlot hits={data.hits} title={s.hitsTitle} />}
            {visual === "row" && <RowTable data={data} anonymized={stage >= 5} kNote={s.kNote} fake={s.fake} rounded={s.rounded} title={stage >= 5 ? s.anonTitle : s.rowTitle} />}
          </div>
        </div>
      </div>
    </div>
  );
}
