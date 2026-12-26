import { useState } from "react";
import type { VNextChartPalette } from "../theme";
import gloss from "./formulaGloss.json";
import { language } from "../../i18n";

/** One file of the owner's formulas, as `GET /market/formulas` lists it. */
export interface FormulaInfo {
  name: string;
  computable: boolean;
  reason: string | null;
  ownerTitle: string | null;
  onPrice: boolean;
}

/** What a mark asks for: to buy, to sell, or nothing (a state or a warning). */
export type Side = "buy" | "sell" | "state";

export interface FormulaLine { name: string | null; values: Array<number | null>; color: string | null; width: number; styles: string[]; drawn: boolean }
export interface FormulaStick { color: string | null; width: number; hollow: boolean; at: number[]; from: Array<number | null>; to: Array<number | null> }
export interface FormulaMark { index: number; price: number | null; ownerWord: string; kind: "text" | "icon"; icon: number | null; color: string | null; above: boolean }

/** One formula computed on one stock. `ownerWord` and the names are the owner's own and are never translated. */
export interface FormulaResult {
  name: string;
  symbol: string;
  computable: boolean;
  reason: string | null;
  ownerTitle?: string | null;
  /** The comments the file begins with, as written. */
  ownerComments?: string[];
  /** What we say of what its numbers are. */
  about?: string[];
  onPrice: boolean;
  lastDay: string;
  dates: string[];
  lines: FormulaLine[];
  sticks: FormulaStick[];
  marks: FormulaMark[];
  ownerCaptions: string[];
  outputs: Array<{ name: string; value: number | null }>;
  signals: Array<{ date: string; ownerWord: string; icon: number | null; close: number | null }>;
  unknown: Array<{ name: string; inputs: string[]; count: number; from: string; to: string }>;
  notes: string[];
  /** The formula only estimates what its name says. */
  estimate?: boolean;
}

/** For each name and word of the formulas: its English, and for a drawn word the side it stands for. */
const WORDS: Record<string, { en: string; side?: string }> = gloss.words;
/** The side an icon number of the programs stands for: up arrows buy, down arrows sell. */
const ICONS: Record<string, string> = gloss.icons;
/** The lines a long formula shows when asked for its main ones only. */
export const MAIN_LINES: Record<string, string[] | undefined> = gloss.mainLines;

/** The word as the owner wrote it, with its meaning behind it on an English page. */
export function glossed(word: string): string {
  const meaning = language === "en" ? WORDS[word]?.en : undefined;
  return meaning && meaning !== word ? `${word} (${meaning})` : word;
}

/** A comment the owner drew on the chart, in English where we have it. */
export const captionText = (text: string): string => (language === "en" ? (gloss.captions as Record<string, string | undefined>)[text] ?? text : text);

/** What a colour of the candles stands for, without the colour's name: each theme draws its own shade. */
export const meaningOf = (word: string): string => (language === "en" ? (gloss.meanings as Record<string, string | undefined>)[word] ?? word : word);
/** The meaning whose square is outlined: its colour is a brighter shade of another's. */
export const OUTLINED = gloss.outlined;

/** The colour a word of the owner's comments names, by its first character. */
export const CAPTION_COLORS: Record<string, string | undefined> = gloss.captionColors;

/** A formula's name on its button: the meaning alone on an English page, where both would take a line more. */
export const buttonName = (word: string): string => (language === "en" ? WORDS[word]?.en ?? word : word);

/** By the icon the formula draws; a text without one, by the table. A word the table does not know asks for nothing. */
export function sideOf({ icon, ownerWord }: { icon: number | null; ownerWord: string }): Side {
  const side = icon === null ? WORDS[ownerWord]?.side : ICONS[String(icon)];
  return side === "buy" || side === "sell" ? side : "state";
}

const NAMED: Record<string, keyof VNextChartPalette["formula"] | "ink" | "muted"> = {
  RED: "red", LIRED: "red", GREEN: "green", LIGREEN: "green", YELLOW: "yellow", BROWN: "orange", CYAN: "cyan", LICYAN: "cyan",
  MAGENTA: "magenta", LIMAGENTA: "magenta", BLUE: "blue", LIBLUE: "blue", WHITE: "ink", BLACK: "ink", GRAY: "muted", GREY: "muted", LIGRAY: "muted",
};
/** Where each hue ends, in degrees of the colour circle. */
const HUES: Array<[number, keyof VNextChartPalette["formula"]]> = [
  [15, "red"], [45, "orange"], [70, "yellow"], [165, "green"], [195, "cyan"], [255, "blue"], [290, "purple"], [345, "magenta"], [360, "red"],
];

/**
 * A formula's colour in the colours of the theme: its own would not be readable on all three. Hex digits are read as red,
 * green, blue, which is what the owner's comments call them (蓝 for 0000FF); 通达信 itself reads them the other way round.
 */
export function formulaColor(color: string | null, palette: VNextChartPalette, otherwise: string = palette.ink): string {
  const code = color?.replace(/^COLOR/, "");
  if (!code) return otherwise;
  let token = NAMED[code];
  if (!token && /^[0-9A-F]{6}$/.test(code)) {
    const [red, green, blue] = [0, 2, 4].map((at) => parseInt(code.slice(at, at + 2), 16));
    const [most, least] = [Math.max(red, green, blue), Math.min(red, green, blue)];
    if (most - least < 32) token = most > 160 ? "ink" : "muted";
    else {
      const turn = most === red ? (green - blue) / (most - least) : most === green ? 2 + (blue - red) / (most - least) : 4 + (red - green) / (most - least);
      const hue = (turn * 60 + 360) % 360;
      token = HUES.find(([end]) => hue < end)?.[1] ?? "red";
    }
  }
  if (!token) return otherwise;
  return token === "ink" ? palette.ink : token === "muted" ? palette.muted : palette.formula[token];
}

const KEY = "quantagent.stock.formulas.v1";
const HIDDEN = "quantagent.stock.lines.v1";

/** A value kept in this browser; an unreadable one is no reason to show no page. */
export function useKept<T>(key: string, initial: T, valid: (saved: unknown) => boolean): [T, (next: T) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const saved: unknown = JSON.parse(localStorage.getItem(key) ?? "null");
      return saved !== null && valid(saved) ? saved as T : initial;
    } catch {
      return initial;
    }
  });
  const keep = (next: T): void => {
    try {
      localStorage.setItem(key, JSON.stringify(next));
    } catch {
      // storage can be switched off
    }
    setValue(next);
  };
  return [value, keep];
}

/** Which formulas are on, in the order they were switched on. */
export function useFormulaChoice(): [string[], (name: string) => void] {
  const [saved, keep] = useKept<unknown[]>(KEY, [], Array.isArray);
  const chosen = saved.filter((name): name is string => typeof name === "string");
  const toggle = (name: string): void => keep(chosen.includes(name) ? chosen.filter((other) => other !== name) : [...chosen, name]);
  return [chosen, toggle];
}

/** The lines switched off, by formula. */
export function useHiddenLines(): [(result: Pick<FormulaResult, "name" | "lines">) => string[], (formula: string, lines: string[]) => void] {
  const [hidden, keep] = useKept<Record<string, string[]>>(HIDDEN, {}, (saved) => typeof saved === "object" && !Array.isArray(saved)
    && Object.values(saved as object).every(Array.isArray));
  // Until its reader has chosen, a formula with a table of main lines shows those only: two dozen lines hide the candles.
  const off = ({ name, lines }: Pick<FormulaResult, "name" | "lines">): string[] => {
    const main = MAIN_LINES[name];
    return hidden[name] ?? (main ? lines.flatMap((line) => (line.drawn && line.name && !main.includes(line.name) ? [line.name] : [])) : []);
  };
  return [off, (formula, lines) => keep({ ...hidden, [formula]: lines })];
}
