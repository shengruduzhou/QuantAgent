import type { KlineBar } from "../../api/types";
import type { VNextChartPalette } from "../theme";
import { formulaColor, MAIN_LINES, sideOf, type FormulaLine, type FormulaMark, type FormulaResult, type FormulaStick, type Side } from "./formulas";

/** A formula with its days found among the bars of the chart: `at[i]` is the bar of its day i, or -1. */
interface Placed {
  result: FormulaResult;
  at: number[];
}

export function placed(result: FormulaResult, dates: string[]): Placed {
  const bar = new Map(dates.map((date, index) => [date, index]));
  return { result, at: result.dates.map((date) => bar.get(date) ?? -1) };
}

/** The values of one line on the bars of the chart. */
export function onBars(values: Array<number | null>, { at }: Placed, length: number): Array<number | null> {
  const result: Array<number | null> = Array(length).fill(null);
  values.forEach((value, index) => { if (at[index] >= 0) result[at[index]] = value; });
  return result;
}

const rose = (bar: KlineBar): boolean => bar.close >= bar.open;

/** How the marks and lines are drawn: how far apart the days are, which lines are switched off, whether the scale is logarithmic. */
export interface Drawn {
  words: boolean;
  /** Over years of days every line is one pixel. */
  thin?: boolean;
  hidden?: string[];
  /** A logarithmic axis has no place for zero and less. */
  positive?: boolean;
  /** Whether a word at this place on the canvas would lie over candles; asked for the marks on the candles only. */
  covered?: (word: { x: number; y: number; width: number; height: number }) => boolean;
}

export const lineColor = (line: FormulaLine, palette: VNextChartPalette): string => formulaColor(line.color, palette, palette.formula.blue);
export const isBars = (line: FormulaLine): boolean => line.styles.some((style) => style === "VOLSTICK" || style === "STICK" || style === "COLORSTICK");

export type Dash = "solid" | "dashed" | "dotted" | number[];
const DASHES: Dash[] = ["solid", "dashed", [9, 3, 2, 3], "dotted"];

/**
 * The kind of each line of a formula. Lines that the owner gave one colour differ by their kind; the main ones are
 * counted first and so stay solid.
 */
export function lineKinds({ name, lines }: FormulaResult, palette: VNextChartPalette): Map<string, Dash> {
  const main = MAIN_LINES[name] ?? [];
  const used = new Map<string, number>();
  const kinds = new Map<string, Dash>();
  const ordered = [...lines].sort((a, b) => Number(main.includes(b.name ?? "")) - Number(main.includes(a.name ?? "")));
  for (const line of ordered) {
    if (!line.drawn || isBars(line)) continue;
    const color = lineColor(line, palette);
    const nth = used.get(color) ?? 0;
    used.set(color, nth + 1);
    kinds.set(line.name ?? "", line.styles.includes("POINTDOT") ? "dotted" : line.styles.includes("DOTLINE") ? "dashed" : DASHES[nth % DASHES.length]);
  }
  return kinds;
}

function lineSeries(line: FormulaLine, found: Placed, bars: KlineBar[], palette: VNextChartPalette, axis: number, { thin, positive }: Drawn, type: Dash) {
  const values = onBars(line.values, found, bars.length).map((value) => (positive && value !== null && value <= 0 ? null : value));
  const color = lineColor(line, palette);
  const common = { name: line.name ?? "", xAxisIndex: axis, yAxisIndex: axis };
  if (isBars(line)) {
    // Volume bars are hollow or filled like the candles; a signed stick is coloured by its side of zero.
    const filled = (value: number, index: number) => line.styles.includes("VOLSTICK")
      ? rose(bars[index]) ? { color: palette.surface, borderColor: palette.positive } : { color: palette.negative }
      : line.styles.includes("COLORSTICK") ? { color: value >= 0 ? palette.positive : palette.negative } : { color };
    return { ...common, type: "bar" as const, data: values.map((value, index) => (value === null ? { value } : { value, itemStyle: filled(value, index) })) };
  }
  // below the candles (z 3), two pixels at most
  return { ...common, type: "line" as const, data: values, showSymbol: false, color, lineStyle: { width: !thin && line.width >= 2 ? 2 : 1, type }, z: 2 };
}

/** What `renderItem` of ECharts is given; only what is used here. */
interface CustomApi {
  value: (dimension: number) => number;
  coord: (point: [number, number]) => number[];
  size: (span: [number, number]) => number[];
}

/**
 * STICKLINE: a bar from one price to another. One that covers exactly the body of its candle is drawn as a candle body,
 * hollow when the day rose, so that the page stays readable without colours under a formula that recolours the candles.
 */
function stickSeries(stick: FormulaStick, found: Placed, bars: KlineBar[], palette: VNextChartPalette, axis: number) {
  const color = formulaColor(stick.color, palette);
  const data = stick.at.flatMap((day, index) => {
    const at = found.at[day];
    const [from, to] = [stick.from[index], stick.to[index]];
    if (at < 0 || from === null || to === null) return [];
    const bar = bars[at];
    // either way round: a formula may write OPEN, CLOSE or the upper end first
    const body = axis === 0 && Math.abs(Math.max(from, to) - Math.max(bar.open, bar.close)) < 1e-3 && Math.abs(Math.min(from, to) - Math.min(bar.open, bar.close)) < 1e-3;
    return [[at, from, to, stick.hollow || (body && bar.close > bar.open) ? 1 : 0]];
  });
  const share = (Math.min(Math.max(stick.width, 0.5), 10) / 10) * 0.8; // of the room of one day
  return {
    type: "custom" as const,
    xAxisIndex: axis,
    yAxisIndex: axis,
    encode: { x: 0, y: [1, 2] },
    data,
    z: 3.5, // a formula's own candle colours lie over the candles
    // a bright green candle of a formula is its sell state: outlined, so that it is not read as an ordinary falling day
    renderItem: (_params: unknown, api: CustomApi) => {
      const [x, from] = api.coord([api.value(0), api.value(1)]);
      const [, to] = api.coord([api.value(0), api.value(2)]);
      const width = Math.max(1, api.size([1, 0])[0] * share);
      return {
        type: "rect" as const,
        shape: { x: x - width / 2, y: Math.min(from, to), width, height: Math.max(1, Math.abs(to - from)) },
        style: api.value(3) ? { fill: palette.surface, stroke: color, lineWidth: 1 }
          : axis === 0 && stick.color === "COLOR00FF00" ? { fill: color, stroke: palette.ink, lineWidth: 1 } : { fill: color },
      };
    },
  };
}

/** An arrow with a stem: up for buying, down for selling; a state is a small diamond. */
const ARROWS: Record<Side, string> = {
  buy: "path://M5,0L10,6L6.5,6L6.5,12L3.5,12L3.5,6L0,6Z",
  sell: "path://M3.5,0L6.5,0L6.5,6L10,6L5,12L0,6L3.5,6Z",
  state: "diamond",
};

/**
 * The words and icons of one formula. The side says the direction: a red arrow up under the bar (or its anchor) to buy,
 * a green arrow down above it to sell. Marks of one bar and side stand under each other so that none covers another.
 */
function markSeries(marks: FormulaMark[], found: Placed, bars: KlineBar[], palette: VNextChartPalette, axis: number, { words, positive, covered }: Drawn) {
  const places = new Map<string, { at: number; side: Side; above: boolean; price: number; words: string[] }>();
  for (const mark of marks) {
    const at = found.at[mark.index];
    if (at < 0 || mark.price === null || (positive && mark.price <= 0)) continue;
    const side = sideOf(mark);
    const above = side === "state" ? mark.above : side === "sell";
    // On the candles an arrow keeps clear of its bar, wherever the formula put it.
    const price = axis !== 0 || side === "state" ? mark.price : above ? Math.max(mark.price, bars[at].high) : Math.min(mark.price, bars[at].low);
    const key = `${at}|${side}|${above}`;
    const place = places.get(key);
    if (place) {
      if (!place.words.includes(mark.ownerWord)) place.words.push(mark.ownerWord);
      place.price = above ? Math.max(place.price, price) : Math.min(place.price, price);
    } else places.set(key, { at, side, above, price, words: [mark.ownerWord] });
  }
  // A word repeated on successive days is written on the first of them; each day keeps its arrow.
  const before = new Set([...places.values()].flatMap(({ at, side, words: said }) => said.map((word) => `${at + 1}|${side}|${word}`)));
  const colors: Record<Side, string> = { buy: palette.positive, sell: palette.negative, state: palette.text };
  return {
    type: "scatter" as const,
    xAxisIndex: axis,
    yAxisIndex: axis,
    z: 6,
    // A word that would cover another or a candle is left out: its arrow stays, and the box and the list name it.
    labelLayout: covered && axis === 0
      ? ({ labelRect }: { labelRect: { x: number; y: number; width: number; height: number } }) => (covered(labelRect) ? { x: -1000, y: -1000, hideOverlap: true } : { hideOverlap: true })
      : { hideOverlap: true },
    data: [...places.values()].map(({ at, side, above, price, words: said }) => ({
      value: [at, price],
      symbol: ARROWS[side],
      // where two words would cover each other the one with the larger mark stays: a buy before a sell before a state
      symbolSize: side === "state" ? (words ? 7 : 4) : words ? (side === "buy" ? [10, 12] : [9, 11]) : [6, 8],
      // the tip of an arrow touches the price
      symbolOffset: side === "state" ? [0, 0] : [0, side === "buy" ? "60%" : "-60%"],
      itemStyle: { color: colors[side] },
      label: {
        show: words && said.some((word) => !before.has(`${at}|${side}|${word}`)), position: above ? "top" as const : "bottom" as const,
        formatter: said.filter((word) => !before.has(`${at}|${side}|${word}`)).join("\n"), color: colors[side], lineHeight: 15,
        textBorderColor: palette.surface, textBorderWidth: 3, // the word stays readable over lines and fills
      },
    })),
  };
}

/** All that one formula draws, on the axis of its panel. */
export function formulaSeries(found: Placed, bars: KlineBar[], palette: VNextChartPalette, axis: number, drawn: Drawn) {
  const { result } = found;
  const kinds = lineKinds(result, palette);
  return [
    ...result.sticks.map((stick) => stickSeries(stick, found, bars, palette, axis)),
    ...result.lines.filter((line) => line.drawn && !drawn.hidden?.includes(line.name ?? ""))
      .map((line) => lineSeries(line, found, bars, palette, axis, drawn, kinds.get(line.name ?? "") ?? "solid")),
    ...(result.marks.length ? [markSeries(result.marks, found, bars, palette, axis, drawn)] : []),
  ];
}
