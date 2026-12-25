import { createElement, Fragment, type ReactNode } from "react";
import english from "./en.json";

/** Texts are written in Chinese in the source. `en.json` maps each of them to its English version;
 *  a test fails when one is missing. The language is fixed while a page is open: `setLanguage` reloads it,
 *  tabs and theme are kept by the workspace. */
export type Language = "zh" | "en";
type Plain = string | number | null | undefined | false;

const KEY = "quantagent.language";
const HOLE = /\{(\d+)(?::([^|{}]*)\|([^{}]*))?\}/g;
const words: Record<string, string> = english;

function stored(): Language {
  try {
    return localStorage.getItem(KEY) === "en" ? "en" : "zh";
  } catch {
    return "zh"; // storage can be switched off
  }
}

export const language: Language = stored();
export const locale = language === "en" ? "en-US" : "zh-CN";
/** Stands between two sentences; Chinese puts nothing there. */
export const gap = language === "en" ? " " : "";
if (typeof document !== "undefined") document.documentElement.lang = locale;

export function setLanguage(next: Language): void {
  localStorage.setItem(KEY, next);
  window.location.reload();
}

const wording = (source: string): string => (language === "en" ? words[source] ?? source : source);
const isOne = (value: unknown): boolean => value === 1 || value === "1";

/** `t("{0} 个候选", n)`; the English version may say `{0} {0:candidate|candidates}`. */
export function t(source: string, ...args: Plain[]): string {
  return wording(source).replace(HOLE, (_hole, index: string, one?: string, many?: string) => {
    const value = args[Number(index)];
    if (one !== undefined) return isOne(value) ? one : many ?? "";
    return value === null || value === undefined || value === false ? "" : String(value);
  });
}

/** Like `t`, for texts with links, code or bold parts inside. */
export function tx(source: string, ...nodes: ReactNode[]): ReactNode {
  const text = wording(source);
  const parts: ReactNode[] = [];
  let from = 0;
  for (const hole of text.matchAll(HOLE)) {
    const value = nodes[Number(hole[1])];
    parts.push(text.slice(from, hole.index), hole[2] === undefined ? value : isOne(value) ? hole[2] : hole[3]);
    from = hole.index + hole[0].length;
  }
  return createElement(Fragment, null, ...parts, text.slice(from));
}
