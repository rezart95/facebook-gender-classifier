import type { DemoStrings } from "../components/demo/types";

export const demoPage = {
  en: {
    title: "From an export to a row of numbers",
    intro:
      "The 2026 pipeline running on an invented Facebook export from 2015: the same code that reads the real exports, recorded stage by stage. Step through it, or press play. Every stage adds to the printout; nothing is thrown away until the last step, where names leave for good.",
    fakeNote: "Invented profile: names from Faker’s Italian locale, chats from a hand-written phrase bank. No real person is shown.",
    traceLink: "The recorded trace (JSON)",
  },
  it: {
    title: "Da un export a una riga di numeri",
    intro:
      "La pipeline del 2026 eseguita su un export Facebook inventato del 2015: lo stesso codice che legge gli export reali, registrato passo per passo. Scorrila oppure premi play. Ogni passaggio si aggiunge alla stampa; nulla viene scartato fino all’ultimo, quando i nomi escono per sempre.",
    fakeNote: "Profilo inventato: nomi dalla localizzazione italiana di Faker, chat da un frasario scritto a mano. Nessuna persona reale è mostrata.",
    traceLink: "La traccia registrata (JSON)",
  },
} as const;

export const demoStrings: Record<"en" | "it", DemoStrings> = {
  en: {
    stages: [
      { title: "Read the page", body: "The export’s messages page, as Facebook wrote it in 2015: one thread, a header per message, the text in a paragraph." },
      { title: "Parse messages", body: "Each message becomes a typed record: thread, sender, a timezone-aware time, text. Here, every message at its date and hour." },
      { title: "Find the owner", body: "The owner is whoever appears across the personal chats. Their messages stay filled; everyone else’s turn to outlines." },
      { title: "Count words", body: "The 2019 dictionary counts emoticons and words, split by owner or others and by personal or group chats. These are this profile’s most frequent hits, one hole each." },
      { title: "Build the row", body: "Everything reduces to one row of features over a twelve-month window. A selection is shown here; the full row has 577." },
      { title: "Anonymize", body: "The name is replaced by a pseudonym, the birth date by an age band, and counts anyone could see are rounded. Names and text never reach the disk." },
    ],
    controls: { prev: "Previous", next: "Next", play: "Play", pause: "Pause", restart: "Replay", stage: "Stage" },
    fake: "invented",
    axisDate: "month of 2015",
    axisHour: "hour of day",
    sender: "sender",
    owner: "owner",
    others: "others",
    hitsTitle: "Dictionary hits, one hole each",
    rowTitle: "The feature row",
    anonTitle: "The anonymized row",
    kNote: "k = 1 here, because one invented profile can never form a group of five. The real tables always go through the k ≥ 5 check.",
    night: "night",
    more: "… {n} more messages",
    rounded: "rounded to 10",
    printout: "Pipeline printout",
  },
  it: {
    stages: [
      { title: "Leggi la pagina", body: "La pagina dei messaggi dell’export, come la scriveva Facebook nel 2015: una conversazione, un’intestazione per messaggio, il testo in un paragrafo." },
      { title: "Analizza i messaggi", body: "Ogni messaggio diventa un record tipizzato: conversazione, mittente, un orario con fuso orario, testo. Qui, ogni messaggio alla sua data e ora." },
      { title: "Trova l’utente", body: "L’utente è chi compare in tutte le chat personali. I suoi messaggi restano pieni; quelli degli altri diventano contorni." },
      { title: "Conta le parole", body: "Il dizionario del 2019 conta emoticon e parole, divise tra utente e altri, chat personali e di gruppo. Queste sono le occorrenze più frequenti del profilo, un foro ciascuna." },
      { title: "Costruisci la riga", body: "Tutto si riduce a una riga di variabili su una finestra di dodici mesi. Qui una selezione; la riga completa ne ha 577." },
      { title: "Anonimizza", body: "Il nome diventa uno pseudonimo, la data di nascita una fascia d’età, e i conteggi visibili a chiunque vengono arrotondati. Nomi e testi non arrivano mai su disco." },
    ],
    controls: { prev: "Indietro", next: "Avanti", play: "Play", pause: "Pausa", restart: "Rivedi", stage: "Passo" },
    fake: "inventato",
    axisDate: "mese del 2015",
    axisHour: "ora del giorno",
    sender: "mittente",
    owner: "utente",
    others: "altri",
    hitsTitle: "Occorrenze nel dizionario, un foro ciascuna",
    rowTitle: "La riga di variabili",
    anonTitle: "La riga anonimizzata",
    kNote: "Qui k = 1, perché un solo profilo inventato non può formare un gruppo di cinque. Le tabelle reali passano sempre il controllo k ≥ 5.",
    night: "notte",
    more: "… altri {n} messaggi",
    rounded: "arrotondato a 10",
    printout: "Stampa della pipeline",
  },
};
