// Stage 1: the export's messages page as a browser shows it, next to the HTML in the printout.
// The export is the user's own, so the page is in Italian whichever language the site is in.
import type { TraceMessage } from "./types";

interface Props {
  page: string;
  messages: TraceMessage[];
  /** How many messages the page holds beyond the ones drawn. */
  more: string;
}

const WEEKDAYS = ["Domenica", "Lunedì", "Martedì", "Mercoledì", "Giovedì", "Venerdì", "Sabato"];
const MONTHS = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre"];

/** The 2015 export's own timestamp wording: "Domenica 18 gennaio 2015 alle ore 1:15 UTC+01". */
function stamp(iso: string): string {
  const y = +iso.slice(0, 4), m = +iso.slice(5, 7), d = +iso.slice(8, 10);
  const day = WEEKDAYS[new Date(Date.UTC(y, m - 1, d)).getUTCDay()];
  return `${day} ${d} ${MONTHS[m - 1]} ${y} alle ore ${+iso.slice(11, 13)}:${iso.slice(14, 16)} UTC${iso.slice(19, 22)}`;
}

export default function PageView({ page, messages, more }: Props) {
  const thread = messages.filter((m) => m.thread === messages[0].thread);
  const title = [...new Set(thread.map((m) => m.sender))].join(", ");
  return (
    <div className="page-view" lang="it">
      <p className="pv-path mono">{page}</p>
      <div className="pv-body">
        <p className="pv-thread">{title}</p>
        {thread.slice(0, 6).map((m, i) => (
          <div key={i} className="pv-msg">
            <p className="pv-head">
              <b>{m.sender}</b> <span>{m.sent_at ? stamp(m.sent_at) : ""}</span>
            </p>
            <p className="pv-text">{m.text}</p>
          </div>
        ))}
      </div>
      <p className="pv-more" lang="">{more}</p>
    </div>
  );
}
