// An axis drawn as a measuring tape: a strip of card with a pointed tip, long labelled ticks and
// short unlabelled ones. Colours come from --tape-fill, --tape-ink and --tape-text on an ancestor.
export interface TapeTick {
  x: number;
  label?: string;
}

interface Props {
  x0: number;
  x1: number;
  y: number;
  ticks: TapeTick[];
  /** Strip height, in the chart's own units. */
  h?: number;
  /** Label size, in the chart's own units. */
  fs?: number;
  title?: string;
}

export default function Tape({ x0, x1, y, ticks, h = 13, fs = 11, title }: Props) {
  const tip = h * 0.7;
  return (
    <g className="tape">
      <path className="tape-strip" d={`M${x0},${y}H${x1}L${x1 + tip},${y + h / 2}L${x1},${y + h}H${x0}Z`} />
      {ticks.map((t, i) => (
        <line key={i} className="tape-tick" x1={t.x} x2={t.x} y1={y} y2={y + (t.label === undefined ? h * 0.42 : h)} />
      ))}
      {ticks.map((t, i) => t.label !== undefined && (
        <text key={i} className="tape-label" x={t.x} y={y + h} dy="1.15em" style={{ fontSize: `calc(${fs}px * var(--k, 1))` }}>
          {t.label}
        </text>
      ))}
      {title && (
        <text className="tape-title" x={(x0 + x1) / 2} y={y + h} dy="2.65em" style={{ fontSize: `calc(${fs * 1.05}px * var(--k, 1))` }}>
          {title}
        </text>
      )}
    </g>
  );
}
