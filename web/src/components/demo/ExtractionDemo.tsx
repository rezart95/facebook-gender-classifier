// The extraction demo: six stages of the real pipeline, recorded on an invented profile.
// Chunks and plot layers accumulate; nothing a stage added is ever taken away.
import { useCallback, useEffect, useRef, useState } from "react";
import { chunks } from "./chunks";
import HitsPlot from "./HitsPlot";
import MessagePlot from "./MessagePlot";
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
    if (box && current) box.scrollTo({ top: Math.max(0, box.scrollTop + current.getBoundingClientRect().top - box.getBoundingClientRect().top - 14) });
  }, [stage]);

  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowRight") go(stage + 1);
    else if (e.key === "ArrowLeft") go(stage - 1);
    else return;
    e.preventDefault();
  };

  const ownerLabel = stage >= 5 ? String(data.participant.pid) : `${data.owner} (${s.fake})`;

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

        <div className="console demo-console" tabIndex={0} aria-label="pipeline printout" ref={consoleBox}>
          {all.slice(0, stage + 1).map((c, i) => (
            <div key={i} className={`chunk ${i === stage ? "current" : ""}`}>
              <div><span className="prompt">&gt;&gt;&gt; </span>{c.call}</div>
              {c.output.map((line, j) => <div key={j} className="out">{line}</div>)}
            </div>
          ))}
        </div>

        <div className="demo-plots">
          <p className="stage-note">{s.stages[stage].body}</p>
          <div className={`layer ${stage >= 1 ? "on" : ""}`} data-stage="parsed">
            <MessagePlot messages={data.messages} owner={data.owner} ownerLabel={ownerLabel} showOwner={stage >= 2} s={s} locale={locale} />
          </div>
          <div className={`layer ${stage >= 3 ? "on" : ""}`} aria-hidden={stage < 3}>
            <h3 className="layer-title">{s.hitsTitle}</h3>
            <HitsPlot hits={data.hits} title={s.hitsTitle} />
          </div>
          <div className={`layer ${stage >= 4 ? "on" : ""}`} aria-hidden={stage < 4}>
            <h3 className="layer-title">{stage >= 5 ? s.anonTitle : s.rowTitle}</h3>
            <RowTable data={data} anonymized={stage >= 5} kNote={s.kNote} fake={s.fake} />
          </div>
        </div>
      </div>
    </div>
  );
}
