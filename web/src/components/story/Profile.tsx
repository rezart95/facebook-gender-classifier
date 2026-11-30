// Step 0: the invented profile, laid out as a 2015 profile page was: a cover, a square picture, an
// About box, friends, photos, wall posts and a chat list. No brand, no logo, nobody real.
// On a narrow screen the page is redrawn compact (440 × 308 of the stage): the cover and name, the
// About box with the label field, and the chats the messages come from.
import type { StoryData, StoryStrings } from "./types";

interface Props {
  data: StoryData;
  s: StoryStrings;
  lang: string;
  compact: boolean;
}

/** Where the chat list puts the k-th message tick of thread `t` (shared with the story). */
export const TICK = (t: number, k: number, compact = false) =>
  compact ? { x: 290 + k * 7.4, y: 192 + t * 24.5 + 17.5 } : { x: 592 + k * 7.4, y: 222 + t * 61 + 38 };

const LEFT = 46, MID = 258, RIGHT = 578;
const clip = (text: string, n: number) => (text.length > n ? `${text.slice(0, n - 1).trimEnd()}…` : text);

export default function Profile({ data, s, lang, compact }: Props) {
  const p = s.profile;
  const date = new Intl.DateTimeFormat(lang, { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  const initials = data.owner.split(" ").map((w) => w[0]).join("");
  const allTabs = [`${p.tabs[0]} ${data.posts}`, p.tabs[1], `${p.tabs[2]} ${data.friends}`, `${p.tabs[3]} ${data.profile.photos}`, `${p.tabs[4]} ${data.total}`];
  const tabs = compact ? allTabs.slice(0, 3) : allTabs;
  // The compact page has a shorter cover: everything under it moves up by `up`.
  const up = compact ? 30 : 0;
  const right = compact ? 470 : 770;
  let tabX = compact ? 146 : 158;
  const about: [string, string][] = [
    [p.studied, p.school],
    [p.lives, data.profile.livesIn],
    [p.from, data.profile.from],
    [p.born, date.format(new Date(data.profile.born))],
  ];

  return (
    <>
      {/* The site's top strip: a search field, then the file label the pipeline gave this profile. */}
      <rect x="74" y="31" width={compact ? 120 : 150} height="13" className="pf-field" />
      <text x="80" y="40.5" className="pf-tiny">{p.search}</text>
      <text x={right - 16} y="41.5" className="pf-file dots" textAnchor="end">{`${data.label} · ${p.invented} · 2015`}</text>

      <rect x="30" y="50" width={right - 30} height={104 - up} className="cover" />
      <rect x="30" y="50" width={right - 30} height={104 - up} fill="url(#cover-hatch)" />
      {compact ? (
        <>
          <rect x="48" y="72" width="84" height="84" className="avatar-edge" />
          <rect x="52" y="76" width="76" height="76" className="avatar" />
          <text x="90" y="126" className="initials" textAnchor="middle">{initials}</text>
          <text x="146" y="115" className="pf-name">{data.owner}</text>
        </>
      ) : (
        <>
          <rect x="48" y="98" width="96" height="96" className="avatar-edge" />
          <rect x="52" y="102" width="88" height="88" className="avatar" />
          <text x="96" y="158" className="initials" textAnchor="middle">{initials}</text>
          <text x="158" y="143" className="pf-name">{data.owner}</text>
        </>
      )}

      {tabs.map((label, i) => {
        const x = tabX, w = label.length * 6.3;
        tabX += w + 22;
        return (
          <g key={label}>
            <text x={x} y={172 - up} className={`pf-tab ${i === 0 ? "now" : ""}`}>{label}</text>
            {i === 0 && <line x1={x} x2={x + w} y1={181 - up} y2={181 - up} className="pf-tab-now" />}
          </g>
        );
      })}
      <line x1="30" x2={right} y1={182 - up} y2={182 - up} className="pf-rule" />

      {/* About, with the field the whole study predicts. */}
      <g transform={`translate(0 ${-up + (compact ? 2 : 0)})`}>
        <rect x={LEFT} y="194" width="200" height="142" className="pf-box" />
        <text x={LEFT + 10} y="211" className="pf-head">{p.about}</text>
        <rect x={LEFT + 8} y="219" width="184" height="20" className="pf-label" />
        <text x={LEFT + 16} y="233" className="pf-row">
          <tspan className="k">{`${p.gender} `}</tspan>
          {data.gender}
        </text>
        <text x={LEFT + 10} y="252" className="pf-note dots">{p.label}</text>
        {about.map(([k, v], i) => (
          <text key={k} x={LEFT + 10} y={271 + i * 16} className="pf-row">
            <tspan className="k">{`${k} `}</tspan>
            {v}
          </text>
        ))}
      </g>

      {compact ? (
        /* Compact: the chats sit beside About, one line per thread, its messages as ticks. */
        <>
          <rect x="258" y="166" width="196" height="150" className="pf-box" />
          <text x="268" y="183" className="pf-head">{`${p.chats} · ${data.total} ${p.messages}`}</text>
          {data.profile.threads.map((th, i) => (
            <g key={i} transform={`translate(268 ${192 + i * 24.5})`}>
              <rect width="14" height="14" className="pf-tile" />
              <text x="7" y="10" className="pf-initials tiny" textAnchor="middle">{th.initials}</text>
              <text x="20" y="8" className="pf-row b small">{th.name}</text>
              <text x="178" y="21" className="pf-count dots" textAnchor="end">{th.n}</text>
            </g>
          ))}
        </>
      ) : (
        <>
          <rect x={LEFT} y="346" width="200" height="112" className="pf-box" />
          <text x={LEFT + 10} y="362" className="pf-head">{`${p.friends} · ${data.friends}`}</text>
          {data.profile.friendInitials.map((f, i) => (
            <g key={i} transform={`translate(${LEFT + 10 + (i % 3) * 62} ${370 + Math.floor(i / 3) * 28})`}>
              <rect width="56" height="24" className="pf-tile" />
              <text x="28" y="16.5" className="pf-initials" textAnchor="middle">{f}</text>
            </g>
          ))}

          <rect x={LEFT} y="468" width="200" height="60" className="pf-box" />
          <text x={LEFT + 10} y="484" className="pf-head">{`${p.photos} · ${data.profile.photos}`}</text>
          {[0, 1, 2].map((i) => (
            <g key={i} transform={`translate(${LEFT + 10 + i * 62} 492)`}>
              <rect width="56" height="30" className="pf-tile" />
              <rect width="56" height="30" fill="url(#cover-hatch)" />
            </g>
          ))}

          {/* Middle column: the composer, then the three newest wall posts. */}
          <rect x={MID} y="194" width="308" height="34" className="pf-box" />
          <text x={MID + 12} y="215" className="pf-row k">{p.compose}</text>
          {data.profile.posts.map((post, i) => {
            const y = 238 + i * 98;
            return (
              <g key={post.date} transform={`translate(${MID} ${y})`}>
                <rect width="308" height="90" className="pf-box" />
                <rect x="10" y="10" width="22" height="22" className="pf-tile" />
                <text x="21" y="24.5" className="pf-initials small" textAnchor="middle">{initials}</text>
                <text x="40" y="19" className="pf-row">
                  <tspan className="b">{data.owner}</tspan>
                  <tspan className="k">{` ${p.actions[post.kind]}`}</tspan>
                </text>
                <text x="40" y="30.5" className="pf-tiny">{date.format(new Date(post.date))}</text>
                {post.kind === "status" && (
                  <>
                    <rect x="12" y="44" width="252" height="4" className="pf-line" />
                    <rect x="12" y="53" width="188" height="4" className="pf-line" />
                  </>
                )}
                {post.kind === "photo" && (
                  <>
                    <rect x="12" y="39" width="132" height="27" className="pf-tile" />
                    <rect x="12" y="39" width="132" height="27" fill="url(#cover-hatch)" />
                  </>
                )}
                {post.kind === "link" && (
                  <>
                    <rect x="12" y="42" width="214" height="4" className="pf-line" />
                    <rect x="12" y="51" width="176" height="15" className="pf-field" />
                    <rect x="18" y="56.5" width="96" height="4" className="pf-line faint" />
                  </>
                )}
                <line x1="10" x2="298" y1="71" y2="71" className="pf-rule thin" />
                <text x="12" y="83" className="pf-tiny act">{`${p.like} · ${p.comment}`}</text>
                <text x="296" y="83" className="pf-tiny" textAnchor="end">{`${post.likes} ${p.likes} · ${post.comments} ${p.comments}`}</text>
              </g>
            );
          })}

          {/* Right column: the chats. Each thread's messages sit under its name as ticks, drawn by the story. */}
          <rect x={RIGHT} y="194" width="176" height="334" className="pf-box" />
          <text x={RIGHT + 10} y="211" className="pf-head">{`${p.chats} · ${data.total} ${p.messages}`}</text>
          {data.profile.threads.map((th, i) => (
            <g key={i} transform={`translate(${RIGHT + 10} ${222 + i * 61})`}>
              <rect width="20" height="20" className="pf-tile" />
              <text x="10" y="13.5" className="pf-initials small" textAnchor="middle">{th.initials}</text>
              <text x="26" y="9" className="pf-row b">{th.name}</text>
              <text x="26" y="20" className="pf-tiny">{clip(th.last, 29)}</text>
              <text x="156" y="41" className="pf-count dots" textAnchor="end">{th.n}</text>
            </g>
          ))}
        </>
      )}
    </>
  );
}
