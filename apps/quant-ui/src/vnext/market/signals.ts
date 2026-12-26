/** The signals of the formulas that are on, one row for what came together. */

import { sideOf, type FormulaResult, type Side } from "./formulas";

export interface SignalRow {
  formula: string;
  /** The first and last day of a run of successive sessions; the same for one day. */
  first: string;
  last: string;
  days: number;
  words: string[];
  sides: Side[];
  /** The close of the first day, when the signal appeared, and of the last. */
  close: number | null;
  lastClose: number | null;
}

/**
 * A word on successive sessions is one row from its first to its last day; words of one formula over the same days
 * stand in one row. Newest first.
 */
export function signalRows(results: FormulaResult[]): SignalRow[] {
  const rows: SignalRow[] = [];
  for (const { name, dates, signals } of results) {
    const session = new Map(dates.map((date, index) => [date, index]));
    const words = new Map<string, Array<{ at: number; side: Side; close: number | null }>>();
    for (const signal of signals) {
      const at = session.get(signal.date);
      if (at === undefined) continue;
      const list = words.get(signal.ownerWord) ?? [];
      list.push({ at, side: sideOf(signal), close: signal.close });
      words.set(signal.ownerWord, list);
    }
    const together = new Map<string, SignalRow>();
    for (const [word, list] of words) {
      list.sort((a, b) => a.at - b.at);
      for (let start = 0, end = 1; end <= list.length; end += 1) {
        if (end < list.length && list[end].at - list[end - 1].at <= 1) continue;
        const run = list.slice(start, end);
        start = end;
        const [first, last] = [run[0].at, run[run.length - 1].at];
        const key = `${first}|${last}`;
        const row = together.get(key)
          ?? { formula: name, first: dates[first], last: dates[last], days: last - first + 1, words: [], sides: [], close: run[0].close, lastClose: run[run.length - 1].close };
        row.words.push(word);
        for (const { side } of run) if (!row.sides.includes(side)) row.sides.push(side);
        together.set(key, row);
      }
    }
    rows.push(...together.values());
  }
  return rows.sort((a, b) => b.last.localeCompare(a.last) || b.first.localeCompare(a.first) || a.formula.localeCompare(b.formula));
}
