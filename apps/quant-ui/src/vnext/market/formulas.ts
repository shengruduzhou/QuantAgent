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

export interface FormulaLine { name: string | null; values: Array<number | null>; color: string | null; width: number; styles: string[]; drawn: boolean }
export interface FormulaStick { color: string | null; width: number; hollow: boolean; at: number[]; from: Array<number | null>; to: Array<number | null> }
export interface FormulaMark { index: number; price: number | null; ownerWord: string; kind: "text" | "icon"; color: string | null; above: boolean }

/** One formula computed on one stock. `ownerWord` and the names are the owner's own and are never translated. */
export interface FormulaResult {
  name: string;
  symbol: string;
  computable: boolean;
  reason: string | null;
  ownerTitle?: string | null;
  onPrice: boolean;
  lastDay: string;
  dates: string[];
  lines: FormulaLine[];
  sticks: FormulaStick[];
  marks: FormulaMark[];
  ownerCaptions: string[];
  outputs: Array<{ name: string; value: number | null }>;
  signals: Array<{ date: string; ownerWord: string; close: number | null }>;
  unknown: Array<{ name: string; inputs: string[]; count: number; from: string; to: string }>;
  notes: string[];
}

/** What the usual names and words of the formulas mean, for a reader of English. */
const GLOSS: Record<string, string> = gloss;

/** The word as the owner wrote it, with its meaning behind it on an English page. */
export function glossed(word: string): string {
  const meaning = language === "en" ? GLOSS[word] : undefined;
  return meaning && meaning !== word ? `${word} (${meaning})` : word;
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

/** Which formulas are on; remembered in this browser, like the other settings of a page. */
export function useFormulaChoice(): [string[], (name: string) => void] {
  const [chosen, setChosen] = useState<string[]>(() => {
    try {
      const saved: unknown = JSON.parse(localStorage.getItem(KEY) ?? "[]");
      return Array.isArray(saved) ? saved.filter((name): name is string => typeof name === "string") : [];
    } catch {
      return []; // an unreadable choice is no reason to show no page
    }
  });
  const toggle = (name: string): void => {
    const next = chosen.includes(name) ? chosen.filter((other) => other !== name) : [...chosen, name];
    try {
      localStorage.setItem(KEY, JSON.stringify(next));
    } catch {
      // storage can be switched off
    }
    setChosen(next);
  };
  return [chosen, toggle];
}
