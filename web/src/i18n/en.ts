export const en = {
  lang: "en",
  htmlTitle: "Facebook activity and a 2019 thesis, rebuilt",
  description:
    "My 2019 Padova Statistics thesis classified the gender label of Facebook users from their activity. This is the 2026 remake: every step rebuilt, checked against the original, and run with the participants protected.",
  nav: { home: "Then and now", extraction: "Extraction", data: "Data", thesis: "2019 thesis (PDF)", code: "Code" },
  langLabel: "Language",
  title: "Can Facebook activity predict the gender on a profile? My 2019 thesis, rebuilt and checked in 2026.",
  subtitle:
    "Bachelor thesis in Statistics, University of Padova, 2019, with Prof. Livio Finos as relatore. Data from the DPSS study by Marino, Finos et al. (2017). Remade in Python, with every value compared against the original table.",
  facetsLabel: "Then and now: four measurements of the 2019 pipeline and the 2026 remake",
  aspects: {
    window: "Observation window (months)",
    features: "Features per profile",
    agreement: "Agreement with the 2019 table (%)",
    protection: "Smallest group a person hides in (k)",
  },
  eras: { "2019": "2019 · R", "2026": "2026 · Python" },
  population: "Counts: the 2019 feature table holds 325 profiles × 530 columns; the 2026 run extracted 367 exports into 577 features; 323 profiles appear in both and were compared value by value; gender labels were checked on the 342 profiles with a 2019 label.",
  legendTitle: "shape",
  marks: {
    checked: "checked against code or data",
    reference: "as published in 2019",
    contradicted: "contradicted by the data",
  },
  caption:
    "Sources: the 2019 thesis and its feature table; extraction golden report (323 profiles compared value by value). Data: DPSS, Marino, Finos, Vieno, Lenzi and Spada (2017), Computers in Human Behavior 73, 541–546. Extraction ported from myFBr (Finos, Marino, Meneghetti, Righetto, Rebecchi) and TextWiller (Finos et al.).",
  actions: {
    extract: "watch an invented profile become numbers",
    thesis: "the original thesis, PDF",
    explore: "367 synthetic participants, 577 features",
    code: "the code and every report",
  },
  findingsTitle: "What rebuilding it showed",
  findings: [
    {
      head: "The window was twelve months, not six.",
      body: "The thesis says the features cover the six months before each download. When I recomputed every feature, the 2019 table only matched a twelve-month window (the median message falls 364 days before the download). The remake uses twelve months and says so.",
    },
    {
      head: "70.4% of the values match exactly, and I can explain the rest.",
      body: "I compared 323 profiles value by value against the 2019 table: 70.4% match exactly, and correlations run 0.95 to 0.99. The gaps come from three bugs in the 2019 myFBr code: HTML entities on pages that were not valid XML, inflated contact counts on XML pages, and the lost patterns for 79 dictionary words, which I rebuilt and calibrated.",
    },
    {
      head: "The gender labels agree for all 342 profiles.",
      body: "The target is the binary “Sesso” field of each 2015 profile page, exactly as in 2019. Predicting it is an exercise in behavioural traces and classification, not a claim about who anyone is.",
    },
  ],
  findingsLink: "Read the full comparison",
  gapsLink: "and the list of known gaps",
  protectTitle: "How the participants are protected",
  protect: [
    {
      head: "No names, anywhere.",
      body: "Each participant gets a pseudonymous ID (P001, P002…), derived with a secret key that never leaves my machine. Names, e-mails and message text are never extracted to disk.",
    },
    {
      head: "Every group has at least five people.",
      body: "Each combination of age band, gender, wave and relationship status covers at least five participants. In this data that meant removing age bands altogether: a few people without a birth date would otherwise stand out.",
    },
    {
      head: "This site runs on synthetic data.",
      body: "The 367 rows here are drawn from a model of aggregate statistics only, then checked: no synthetic row sits closer to a real one than real rows sit to each other. Real, pseudonymous data appears only after written agreement from Prof. Finos and DPSS.",
    },
    {
      head: "The demo profile is invented.",
      body: "The extraction demo runs on a fake export: names from Faker’s Italian locale, chats from a phrase bank I wrote by hand.",
    },
  ],
  figureTitle: "One figure, then and now",
  figureThen: "2019: base R, from the thesis (real participants, aggregate density).",
  figureNow: "2026: the same quantity in ggplot grammar, from the synthetic data.",
  figureNowNote: "Synthetic: drawn from a model of aggregates, so the shapes are smoothed and say nothing new about the study.",
  figureQuantity: "Share of name-classified people in the chats with a female first name",
  densityLabel: "density",
  genderLabels: { F: "F", M: "M" },
  footerSynthetic: "No real participant appears on this site. Data shown is synthetic or invented.",
  footerLicence: "Code under GPL-3.0-or-later.",
  fake: "invented profile",
} as const;

export type Strings = typeof en;
