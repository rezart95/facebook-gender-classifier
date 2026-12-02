// Stage 2: every parsed message punched on a card at its date and hour. Stage 3: the owner's
// messages stay punched; everyone else's turn to printed outlines. Form, not hue.
import type { DemoStrings, TraceMessage } from "./types";

interface Props {
  messages: TraceMessage[];
  owner: string;
  ownerLabel: string;
  showOwner: boolean;
  s: DemoStrings;
  locale: string;
}

const W = 560, H = 330, L = 62, R = 16, T = 34, B = 50;
const HOURS = [0, 6, 12, 18, 24];
const NIGHT_END = 6;

function hourOf(iso: string): number {
  const [h, m] = iso.slice(11, 16).split(":").map(Number);
  return h + m / 60;
}

export default function MessagePlot({ messages, owner, ownerLabel, showOwner, s, locale }: Props) {
  const dated = messages.filter((m): m is TraceMessage & { sent_at: string } => m.sent_at !== null);
  const days = dated.map((m) => Date.parse(m.sent_at.slice(0, 10)));
  // The whole calendar year, with midnight at the top: the same card as the story's timeline.
  const year = new Date(Math.min(...days)).getUTCFullYear();
  const lo = Date.UTC(year, 0, 1), hi = Date.UTC(year + 1, 0, 1);
  const px = (d: number) => L + 6 + ((d - lo) / (hi - lo || 1)) * (W - L - R - 12);
  const py = (h: number) => T + (h / 24) * (H - T - B);
  const months = Array.from({ length: 12 }, (_, i) => Date.UTC(year, i, 1));
  const mid = (i: number) => (months[i] + (months[i + 1] ?? hi)) / 2;
  const fmt = new Intl.DateTimeFormat(locale, { month: "short", timeZone: "UTC" });
  const label = `${s.axisDate} × ${s.axisHour}: ${dated.length}${showOwner ? `. ${ownerLabel}, ${s.others}` : ""}`;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="plot" role="img" aria-label={label} preserveAspectRatio="xMidYMin meet">
      <path d={`M16,0H${W}V${H}H0V16Z`} className="sheet" />
      <defs>
        <pattern id="demo-night" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="7" className="night-hatch" />
        </pattern>
      </defs>
      <rect x={L} y={py(0)} width={W - L - R} height={py(NIGHT_END) - py(0)} fill="url(#demo-night)" />
      <text x={L - 7} y={py(NIGHT_END / 2) + 4} textAnchor="end" className="night-label">{s.night}</text>
      {[...months, hi].map((m) => <line key={m} x1={px(m)} x2={px(m)} y1={H - B} y2={H - B + 5} className="grid solid" />)}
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
      {months.map((m, i) => <text key={m} x={px(mid(i))} y={H - B + 17} textAnchor="middle" className="tick">{fmt.format(m)}</text>)}
      {HOURS.map((h) => <text key={h} x={L - 7} y={py(h) + 4} textAnchor="end" className="tick">{`${String(h).padStart(2, "0")}:00`}</text>)}
      <text x={(L + W - R) / 2} y={H - 13} textAnchor="middle" className="axis-title">{s.axisDate}</text>
      <text transform={`translate(15 ${(T + H - B) / 2}) rotate(-90)`} textAnchor="middle" className="axis-title">{s.axisHour}</text>

      {/* The key sits in the card's top margin, clear of every message. */}
      {showOwner && (
        <g transform={`translate(${L} 11)`} className="legend">
          <rect x="0" y="0" width="5.2" height="11" rx="0.8" className="dot owner" />
          <text x="12" y="9.5" className="legend-text">{ownerLabel}</text>
          <rect x={ownerLabel.length * 6.7 + 30} y="0" width="5.2" height="11" rx="0.8" className="dot other" />
          <text x={ownerLabel.length * 6.7 + 42} y="9.5" className="legend-text">{s.others}</text>
        </g>
      )}
    </svg>
  );
}
