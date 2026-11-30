// Geometry and encoding of an IBM 80-column punched card, in hundredths of an inch.
// A card is 7.375 × 3.25 in; 80 columns at 0.087 in; 12 rows at 0.25 in (rows 12, 11, then 0–9).
export const CARD_W = 737.5;
export const CARD_H = 325;
export const COLS = 80;
export const ROWS = [12, 11, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9] as const;
export type Row = (typeof ROWS)[number];
export const HOLE_W = 5.5;
export const HOLE_H = 12.5;

/** Centre x of column c (1-based). */
export const colX = (c: number) => 25.1 + (c - 1) * 8.7;
/** Centre y of a row. */
export const rowY = (r: Row) => 25 + ROWS.indexOf(r) * 25;

/** Hollerith code for one character: the rows punched in its column. */
export function hollerith(ch: string): Row[] {
  const c = ch.toUpperCase();
  if (c >= "0" && c <= "9") return [Number(c) as Row];
  if (c >= "A" && c <= "I") return [12, (c.charCodeAt(0) - 64) as Row];
  if (c >= "J" && c <= "R") return [11, (c.charCodeAt(0) - 73) as Row];
  if (c >= "S" && c <= "Z") return [0, (c.charCodeAt(0) - 81) as Row];
  if (c === "-") return [11];
  if (c === "&") return [12];
  if (c === "/") return [0, 1];
  if (c === ".") return [12, 3, 8];
  return [];
}

export interface Hole {
  col: number;
  row: Row;
}

/** Punch a string starting at column `from`; spaces leave the column blank. */
export function punch(text: string, from = 1): Hole[] {
  return [...text].flatMap((ch, i) => hollerith(ch).map((row) => ({ col: from + i, row })));
}
