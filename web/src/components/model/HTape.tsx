// The measuring-tape axis in HTML, for charts whose rows are HTML and whose width follows the
// column: the same strip, tip and ticks as chart/Tape, with labels that keep their size.
interface Props {
  min: number;
  max: number;
  ticks: { v: number; label?: string }[];
  title?: string;
  /** What the low and the high end of the scale mean. */
  ends?: [string, string];
}

export default function HTape({ min, max, ticks, title, ends }: Props) {
  return (
    <div className="htape" aria-hidden="true">
      <div className="htape-run">
        <div className="htape-strip" />
        {ticks.map((t) => (
          <span key={t.v} className={`htape-tick ${t.label === undefined ? "minor" : ""}`} style={{ left: `${((t.v - min) / (max - min)) * 100}%` }}>
            {t.label !== undefined && <b>{t.label}</b>}
          </span>
        ))}
      </div>
      {ends && (
        <p className="htape-ends">
          <span>{ends[0]}</span>
          <span>{ends[1]}</span>
        </p>
      )}
      {title && <p className="htape-title">{title}</p>}
    </div>
  );
}
