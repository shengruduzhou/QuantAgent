import type { KlineBar } from "../../api/types";
import type { VNextChartPalette } from "../theme";
import { formulaColor, type FormulaLine, type FormulaMark, type FormulaResult, type FormulaStick } from "./formulas";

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

function lineSeries(line: FormulaLine, found: Placed, bars: KlineBar[], palette: VNextChartPalette, axis: number) {
  const values = onBars(line.values, found, bars.length);
  const color = formulaColor(line.color, palette, palette.formula.blue);
  const common = { name: line.name ?? "", xAxisIndex: axis, yAxisIndex: axis };
  if (line.styles.some((style) => style === "VOLSTICK" || style === "STICK" || style === "COLORSTICK")) {
    // Volume bars are hollow or filled like the candles; a signed stick is coloured by its side of zero.
    const filled = (value: number, index: number) => line.styles.includes("VOLSTICK")
      ? rose(bars[index]) ? { color: palette.surface, borderColor: palette.positive } : { color: palette.negative }
      : line.styles.includes("COLORSTICK") ? { color: value >= 0 ? palette.positive : palette.negative } : { color };
    return { ...common, type: "bar" as const, data: values.map((value, index) => (value === null ? { value } : { value, itemStyle: filled(value, index) })) };
  }
  const type = line.styles.includes("POINTDOT") ? "dotted" as const : line.styles.includes("DOTLINE") ? "dashed" as const : "solid" as const;
  return { ...common, type: "line" as const, data: values, showSymbol: false, color, lineStyle: { width: Math.min(line.width, 3), type }, z: 3 };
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
    z: 2.5,
    renderItem: (_params: unknown, api: CustomApi) => {
      const [x, from] = api.coord([api.value(0), api.value(1)]);
      const [, to] = api.coord([api.value(0), api.value(2)]);
      const width = Math.max(1, api.size([1, 0])[0] * share);
      return {
        type: "rect" as const,
        shape: { x: x - width / 2, y: Math.min(from, to), width, height: Math.max(1, Math.abs(to - from)) },
        style: api.value(3) ? { fill: palette.surface, stroke: color, lineWidth: 1 } : { fill: color },
      };
    },
  };
}

/** The words and icons of one formula, the ones of one bar and side under each other so that none covers another. */
function markSeries(marks: FormulaMark[], found: Placed, palette: VNextChartPalette, axis: number, words: boolean) {
  const places = new Map<string, { at: number; above: boolean; price: number; words: string[]; color: string }>();
  for (const mark of marks) {
    const at = found.at[mark.index];
    if (at < 0 || mark.price === null) continue;
    const key = `${at}|${mark.above}`;
    const place = places.get(key);
    if (place) {
      if (!place.words.includes(mark.ownerWord)) place.words.push(mark.ownerWord);
      place.price = mark.above ? Math.max(place.price, mark.price) : Math.min(place.price, mark.price);
    } else places.set(key, { at, above: mark.above, price: mark.price, words: [mark.ownerWord], color: formulaColor(mark.color, palette) });
  }
  return {
    type: "scatter" as const,
    xAxisIndex: axis,
    yAxisIndex: axis,
    symbol: "diamond",
    symbolSize: words ? 7 : 3, // over years of days, larger ones would hide the prices
    z: 4,
    // A word that would cover another is left out: its diamond stays, and the tooltip and the list name it.
    labelLayout: { hideOverlap: true },
    data: [...places.values()].map(({ at, above, price, words: said, color }) => ({
      value: [at, price],
      itemStyle: { color },
      label: { show: words, position: above ? "top" as const : "bottom" as const, formatter: said.join("\n"), color, lineHeight: 15 },
    })),
  };
}

/** All that one formula draws, on the axis of its panel. */
export function formulaSeries(found: Placed, bars: KlineBar[], palette: VNextChartPalette, axis: number, words: boolean) {
  const { result } = found;
  return [
    ...result.sticks.map((stick) => stickSeries(stick, found, bars, palette, axis)),
    ...result.lines.filter((line) => line.drawn).map((line) => lineSeries(line, found, bars, palette, axis)),
    ...(result.marks.length ? [markSeries(result.marks, found, palette, axis, words)] : []),
  ];
}
