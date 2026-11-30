// Invented details for the story's 2015 profile page. The owner and her chat contacts come from the
// fake trace (data/demo/trace-fake-01.json); the three extra friends and the two towns were drawn
// from Faker's Italian locale (seed 2015). The birth date is made up to fit the trace's age band
// (22–24 in 2015). Nothing here describes a participant.
export const FAKE_PROFILE = {
  extraFriends: ["Lilla Borsiere", "Eugenia Bartoli", "Domenico Bruscantini"],
  livesIn: "Porto San Paolo",
  from: "Villa Favale",
  born: "1992-05-14",
  photos: 12,
  /** The three newest wall posts drawn on the page; the trace only records how many there are. */
  posts: [
    { kind: "status", date: "2015-11-28", likes: 14, comments: 3 },
    { kind: "photo", date: "2015-11-21", likes: 31, comments: 6 },
    { kind: "link", date: "2015-11-09", likes: 5, comments: 1 },
  ],
} as const;
