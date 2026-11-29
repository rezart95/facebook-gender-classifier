import { en } from "./en";
import { it } from "./it";

export type Lang = "en" | "it";
export const strings = { en, it } as const;

/** Each page's slug per language, so the toggle lands on the same page. */
export const ROUTES = {
  home: { en: "/en/", it: "/it/" },
  extraction: { en: "/en/extraction/", it: "/it/estrazione/" },
  data: { en: "/en/data/", it: "/it/dati/" },
} as const;

export type Page = keyof typeof ROUTES;

export function t(lang: Lang) {
  return strings[lang];
}
