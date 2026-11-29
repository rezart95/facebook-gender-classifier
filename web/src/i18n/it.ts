import type { Strings } from "./en";

type Widen<T> = T extends string ? string : T extends readonly (infer U)[] ? readonly Widen<U>[] : { [K in keyof T]: Widen<T[K]> };

export const it: Widen<Strings> = {
  lang: "it",
  htmlTitle: "L’attività su Facebook e una tesi del 2019, ricostruita",
  description:
    "La mia tesi triennale in Statistica (Padova, 2019) classificava l’etichetta di genere degli utenti Facebook a partire dalla loro attività. Questo è il rifacimento del 2026: ogni passaggio ricostruito, confrontato con l’originale ed eseguito proteggendo i partecipanti.",
  nav: { home: "Allora e oggi", extraction: "Estrazione", data: "Dati", thesis: "Tesi 2019 (PDF)", code: "Codice" },
  langLabel: "Lingua",
  title: "L’attività su Facebook può prevedere il genere di un profilo? La mia tesi del 2019, ricostruita e verificata nel 2026.",
  subtitle:
    "Tesi triennale in Statistica, Università di Padova, 2019, relatore il Prof. Livio Finos. Dati dallo studio DPSS di Marino, Finos et al. (2017). Rifatta in Python, confrontando ogni valore con la tabella originale.",
  facetsLabel: "Allora e oggi: quattro misure della pipeline del 2019 e del rifacimento del 2026",
  aspects: {
    window: "Finestra di osservazione (mesi)",
    features: "Variabili per profilo",
    agreement: "Accordo con la tabella 2019 (%)",
    protection: "Gruppo più piccolo in cui si nasconde una persona (k)",
  },
  eras: { "2019": "2019 · R", "2026": "2026 · Python" },
  population: "Conteggi: la tabella del 2019 contiene 325 profili × 530 colonne; l’esecuzione del 2026 ha estratto 367 export in 577 variabili; 323 profili compaiono in entrambe e sono stati confrontati valore per valore; le etichette di genere sono state verificate sui 342 profili con un’etichetta del 2019.",
  legendTitle: "forma",
  marks: {
    checked: "verificato su codice o dati",
    reference: "come pubblicato nel 2019",
    contradicted: "smentito dai dati",
  },
  caption:
    "Fonti: la tesi del 2019 e la sua tabella delle variabili; report di confronto dell’estrazione (323 profili confrontati valore per valore). Dati: DPSS, Marino, Finos, Vieno, Lenzi e Spada (2017), Computers in Human Behavior 73, 541–546. Estrazione portata da myFBr (Finos, Marino, Meneghetti, Righetto, Rebecchi) e TextWiller (Finos et al.).",
  actions: {
    extract: "un profilo inventato che diventa numeri",
    thesis: "la tesi originale, PDF",
    explore: "367 partecipanti sintetici, 577 variabili",
    code: "il codice e tutti i report",
  },
  findingsTitle: "Cosa ha mostrato ricostruirla",
  findings: [
    {
      head: "La finestra era di dodici mesi, non sei.",
      body: "La tesi dice che le variabili coprono i sei mesi prima di ogni download. Ricalcolando ogni variabile, la tabella del 2019 coincide solo con una finestra di dodici mesi (il messaggio mediano cade 364 giorni prima del download). Il rifacimento usa dodici mesi e lo dichiara.",
    },
    {
      head: "Il 70,4% dei valori coincide esattamente, e il resto lo so spiegare.",
      body: "Ho confrontato 323 profili valore per valore con la tabella del 2019: il 70,4% coincide esattamente e le correlazioni vanno da 0,95 a 0,99. Le differenze vengono da tre bug del codice myFBr del 2019: entità HTML nelle pagine che non erano XML valido, conteggi dei contatti gonfiati nelle pagine XML e i pattern perduti per 79 parole del dizionario, che ho ricostruito e calibrato.",
    },
    {
      head: "Le etichette di genere coincidono per tutti i 342 profili.",
      body: "Il target è il campo binario “Sesso” di ogni pagina profilo del 2015, esattamente come nel 2019. Prevederlo è un esercizio su tracce di comportamento e classificazione, non un giudizio su chi sia una persona.",
    },
  ],
  findingsLink: "Leggi il confronto completo",
  gapsLink: "e l’elenco delle differenze note",
  protectTitle: "Come sono protetti i partecipanti",
  protect: [
    {
      head: "Nessun nome, da nessuna parte.",
      body: "Ogni partecipante riceve un identificativo pseudonimo (P001, P002…), ricavato con una chiave segreta che non lascia mai il mio computer. Nomi, e-mail e testi dei messaggi non vengono mai salvati su disco.",
    },
    {
      head: "Ogni gruppo conta almeno cinque persone.",
      body: "Ogni combinazione di fascia d’età, genere, ondata e stato sentimentale copre almeno cinque partecipanti. In questi dati ha significato togliere del tutto le fasce d’età: altrimenti poche persone senza data di nascita sarebbero riconoscibili.",
    },
    {
      head: "Questo sito usa dati sintetici.",
      body: "Le 367 righe qui sono generate da un modello di sole statistiche aggregate, poi verificate: nessuna riga sintetica è più vicina a una reale di quanto le righe reali lo siano tra loro. I dati reali, pseudonimi, compariranno solo dopo l’accordo scritto del Prof. Finos e del DPSS.",
    },
    {
      head: "Il profilo della demo è inventato.",
      body: "La demo di estrazione gira su un export finto: nomi dalla localizzazione italiana di Faker, chat da un frasario scritto a mano.",
    },
  ],
  figureTitle: "Un grafico, allora e oggi",
  figureThen: "2019: R base, dalla tesi (partecipanti reali, densità aggregata).",
  figureNow: "2026: la stessa grandezza nella grammatica di ggplot, dai dati sintetici.",
  figureNowNote: "Sintetici: generati da un modello di aggregati, quindi le forme sono smussate e non dicono nulla di nuovo sullo studio.",
  figureQuantity: "Quota di persone classificate dal nome con un nome femminile",
  densityLabel: "densità",
  genderLabels: { F: "F", M: "M" },
  footerSynthetic: "Nessun partecipante reale compare su questo sito. I dati mostrati sono sintetici o inventati.",
  footerLicence: "Codice sotto licenza GPL-3.0-or-later.",
  fake: "profilo inventato",
};
