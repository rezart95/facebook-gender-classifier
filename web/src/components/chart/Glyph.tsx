/** The female (circle and cross) and male (circle and arrow) symbols, drawn as strokes, never typed. */
export default function Glyph({ kind, x, y, r, className }: { kind: string; x: number; y: number; r: number; className?: string }) {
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
