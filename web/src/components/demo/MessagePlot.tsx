// Layer 1 (stage 2): every parsed message punched on a card at its date and hour. Layer 2 (stage 3):
// the owner's messages stay punched; everyone else's turn to printed outlines. Form, not hue.
import type { DemoStrings, TraceMessage } from "./types";

interface Props {
  messages: TraceMessage[];
  owner: string;
  ownerLabel: string;
  showOwner: boolean;
  s: DemoStrings;
  locale: string;
}

const W = 560, H = 270, L = 40, R = 18, T = 12, B = 36;
const HOURS = [0, 6, 12, 18, 24];

function hourOf(iso: string): number {
  const [h, m] = iso.slice(11, 16).split(":").map(Number);
  return h + m / 60;
}

export default function MessagePlot({ messages, owner, ownerLabel, showOwner, s, locale }: Props) {
  const dated = messages.filter((m): m is TraceMessage & { sent_at: string } => m.sent_at !== null);
  const days = dated.map((m) => Date.parse(m.sent_at.slice(0, 10)));
  const lo = Math.min(...days), hi = Math.max(...days);
  const px = (d: number) => L + ((d - lo) / (hi - lo || 1)) * (W - L - R);
  const py = (h: number) => T + (1 - h / 24) * (H - T - B);
  const months: number[] = [];
  const start = new Date(lo);
  for (let d = new Date(start.getFullYear(), start.getMonth() + 1, 1); d.getTime() <= hi; d.setMonth(d.getMonth() + 2)) months.push(d.getTime());
  const fmt = new Intl.DateTimeFormat(locale, { month: "short", year: "2-digit" });

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="plot" role="img" aria-label={`${s.axisDate} × ${s.axisHour}: ${dated.length}`}>
      <path d={`M16,2H${W - 2}V${H - B + 10}H2V16Z`} className="sheet" />
      {months.map((m) => <line key={m} x1={px(m)} x2={px(m)} y1={T} y2={H - B} className="grid" />)}
      {HOURS.map((h) => <line key={h} x1={L} x2={W - R} y1={py(h)} y2={py(h)} className="grid" />)}
      {dated.map((m, i) => {
        const isOwner = showOwner && m.sender === owner;
        return (
          <rect
            key={i}
            className={`dot ${isOwner || !showOwner ? "owner" : "other"}`}
            style={{ animationDelay: `${Math.min(i, 49) * 14}ms` }}
            x={px(Date.parse(m.sent_at.slice(0, 10))) - 2.6}
            y={py(hourOf(m.sent_at)) - 5.5}
            width="5.2"
            height="11"
            rx="0.8"
          >
            <title>{`${m.sent_at.slice(0, 16).replace("T", " ")} · ${m.sender === owner ? ownerLabel : s.others}`}</title>
          </rect>
        );
      })}
      {months.map((m) => <text key={m} x={px(m)} y={H - B + 16} textAnchor="middle" className="tick">{fmt.format(m)}</text>)}
      {HOURS.map((h) => <text key={h} x={L - 7} y={py(h) + 4} textAnchor="end" className="tick">{`${String(h).padStart(2, "0")}:00`}</text>)}

      {showOwner && (
        <g transform={`translate(${L + 8} ${T + 8})`} className="legend">
          <rect width="160" height="44" className="legend-bg" />
          <rect x="9" y="8.5" width="5.2" height="11" rx="0.8" className="dot owner" />
          <text x="24" y="18" className="legend-text">{ownerLabel}</text>
          <rect x="9" y="26.5" width="5.2" height="11" rx="0.8" className="dot other" />
          <text x="24" y="36" className="legend-text">{s.others}</text>
        </g>
      )}
    </svg>
  );
}
