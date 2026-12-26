import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import type { EChartsOption } from "echarts";
import type { EChartsType } from "echarts/core";
import type { KlineBar } from "../../api/types";
import { EChart } from "../../components/EChart";
import { tooltipLines } from "../../components/tooltip";
import { useTimeWindow } from "../../hooks/useTimeWindow";
import { formatAmount, formatCompact, formatNumber, signed } from "../../utils/format";
import { useVNextChartPalette, type VNextChartPalette } from "../theme";
import { chartLayout, MOST_PANES, type Pane } from "./chartLayout";
import { formulaSeries, isBars, lineColor, lineKinds, onBars, placed, type Dash } from "./formulaSeries";
import { buttonName, CAPTION_COLORS, captionText, formulaColor, meaningOf, OUTLINED, glossed, MAIN_LINES, sideOf, useHiddenLines, useKept, type FormulaResult, type Side } from "./formulas";
import { gap, locale, t } from "../../i18n";

/** Preset ranges, in trading sessions counted back from the latest bar. */
const YEAR = 250;
const RANGES: Array<[string, number]> = [[t("60 日"), 60], [t("120 日"), 120], [t("1 年"), YEAR], [t("全部"), Number.POSITIVE_INFINITY]];
/** With more days than this in the window the words of the marks would cover each other and the candles. */
const DENSE = 260;
/** A narrow screen has room for fewer. */
const DENSE_NARROW = 120;
/** With more than this every line is one pixel. */
const CROWDED = 1500;
/** A date field hands over 0202-03-16 while the year is being written. */
const WHOLE_DATE = /^[1-9]\d{3}-\d\d-\d\d$/;
/** A formula with more lines than this offers to show fewer. */
const MANY = 8;
const NONE: FormulaResult[] = [];
/** A pane with more values than this keeps the owner's names; the meaning is on the name itself. With more lines than
 *  this switched off, its title leaves them out and they are switched from a list. */
const LONG = 6;
/** A day on which the price was restated or a distribution announced; amounts per share, null where not known. */
export interface ExDate { date: string; cash: number | null; bonus: number | null; transfer: number | null }
const NO_EX: ExDate[] = [];
const SIDES: Record<Side, string> = { buy: t("买"), sell: t("卖"), state: t("状态") };

function movingAverage(bars: KlineBar[], period: number): Array<number | null> {
  const result: Array<number | null> = Array(bars.length).fill(null);
  let sum = 0;
  for (let index = 0; index < bars.length; index += 1) {
    sum += bars[index].close;
    if (index >= period) sum -= bars[index - period].close;
    if (index >= period - 1) result[index] = sum / period;
  }
  return result;
}

const compactFigure = (value: number): string => new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 1 }).format(value);
const figure = (value: number | null): string => (value === null ? "—" : Math.abs(value) >= 1e5 ? formatCompact(value) : formatNumber(value));
const scaleOf = (bar: KlineBar): number => (bar as KlineBar & { scale?: number | null }).scale ?? 1;
/** Whether a bar's volume was restated for later share changes. */
const restated = (bar: KlineBar): boolean => Math.abs(scaleOf(bar) - 1) > 1e-9;

/** The bars as they traded, from the adjusted ones and the factor of each. */
function traded(bars: KlineBar[]): KlineBar[] {
  const price = (value: number, scale: number): number => Math.round((value / scale) * 100) / 100;
  return bars.map((bar) => {
    const scale = scaleOf(bar);
    return { ...bar, open: price(bar.open, scale), high: price(bar.high, scale), low: price(bar.low, scale), close: price(bar.close, scale),
      volume: typeof bar.volume === "number" ? Math.round(bar.volume * scale) : bar.volume, scale: 1 } as KlineBar;
  });
}

/** What the window has left for the chart below everything that stands above it on the page, as the page is first shown. */
function roomBelow(element: HTMLElement): number {
  const pane = element.closest(".vnext-workspace-pane");
  const top = element.getBoundingClientRect().top;
  return pane?.clientHeight ? pane.clientHeight - (top - pane.getBoundingClientRect().top + pane.scrollTop) - 12 : window.innerHeight - (top + window.scrollY) - 12;
}

type Extent = { min: number; max: number };
/** What the words and arrows of the marks need, in pixels, under the lowest and over the highest value of a plot. */
function room(results: FormulaResult[], words: boolean): { below: number; above: number } {
  let below = 0;
  let above = 0;
  for (const mark of results.flatMap(({ marks }) => marks)) {
    const side = sideOf(mark);
    if (side === "buy" || (side === "state" && !mark.above)) below = words ? 50 : 18;
    else above = words ? 46 : 18;
  }
  return { below, above };
}

/** Axis ends that keep that room free, so that no mark is printed over a title, the dates or the next pane. */
function ends({ below, above }: { below: number; above: number }, height: number) {
  const values = Math.max(height - below - above, height / 3);
  return {
    ...(below ? { min: ({ min, max }: Extent) => min - (max - min) * (below / values) } : {}),
    ...(above ? { max: ({ min, max }: Extent) => max + (max - min) * (above / values) } : {}),
    ...(below || above ? { axisLabel: { showMinLabel: false, showMaxLabel: false } } : {}),
  };
}

function priceAxis(log: boolean, marks: { below: number; above: number }, height: number) {
  if (!log) return { scale: true, splitArea: { show: false }, ...ends(marks, height) };
  const values = Math.max(height - marks.below - marks.above, height / 3);
  return {
    type: "log" as const, splitArea: { show: false },
    min: ({ min, max }: Extent) => min * 0.97 / (max / min) ** (marks.below / values),
    max: ({ min, max }: Extent) => max * 1.03 * (max / min) ** (marks.above / values),
    axisLabel: { formatter: (value: number) => formatNumber(value), ...(marks.below || marks.above ? { showMinLabel: false, showMaxLabel: false } : {}) },
  };
}

/** About how wide a text is at the small size: a Chinese character is nearly twice a Latin one. */
const wide = (text: string): number => [...text].reduce((sum, letter) => sum + (letter.charCodeAt(0) > 255 ? 13 : 7), 0);

/** What was announced for an ex-date, per ten shares as the notices state it; empty where no amount is known. */
export function amounts({ cash, bonus, transfer }: ExDate): string {
  return [
    cash ? t("派 {0} 元", formatNumber(cash * 10)) : "", bonus ? t("送 {0} 股", formatNumber(bonus * 10)) : "", transfer ? t("转增 {0} 股", formatNumber(transfer * 10)) : "",
  ].filter(Boolean).join(t("、"));
}

const announced = (ex: ExDate): string => (amounts(ex) ? t("除权除息：每 10 股{0}", amounts(ex)) : t("除权除息：本机没有公告金额"));

/** A short sample of a line, so that lines of one colour can be told apart in the legend. */
function Sample({ color, kind }: { color: string; kind: Dash }): JSX.Element {
  const dashes = kind === "solid" ? undefined : kind === "dashed" ? "5 2" : kind === "dotted" ? "2 2" : "6 2 2 2";
  return <svg aria-hidden="true" width="18" height="6" style={{ color }}><line x1="0" y1="3" x2="18" y2="3" stroke="currentColor" strokeWidth="2" strokeDasharray={dashes} /></svg>;
}

const matches = (media: string): boolean => typeof window.matchMedia === "function" && window.matchMedia(media).matches;

const namesColours = (text: string): boolean => text.split(/[\s/]+/).filter((part) => CAPTION_COLORS[part.charAt(0)]).length >= 2;

/** A formula's comment as the owner wrote it; where it names the colours of the candles, a square of each and its meaning. */
function Caption({ text, palette }: { text: string; palette: VNextChartPalette }): JSX.Element {
  const parts = text.split(/([\s/]+)/);
  if (!namesColours(text)) return <small>{captionText(text)}</small>;
  return (
    <small className="kline-key">{parts.map((part, index) => {
      const color = CAPTION_COLORS[part.charAt(0)];
      const meaning = part.slice(1);
      if (!color) return captionText(part);
      // selling is painted a brighter green than a falling day: in one theme green, told apart by its outline
      return <span key={index} title={part}><i aria-hidden="true" data-outlined={meaning === OUTLINED || undefined} style={{ background: formulaColor(color, palette) }} />{meaning === OUTLINED ? t("{0}（描边）", meaningOf(meaning)) : meaningOf(meaning)}</span>;
    })}</small>
  );
}

interface Props {
  bars: KlineBar[];
  symbol: string;
  formulas?: FormulaResult[];
  tools?: ReactNode;
  exDates?: ExDate[];
  /** Days drawn from a snapshot record that the capture marked as doubtful. */
  doubtfulDays?: string[];
  /** Up to which day the adjustment factors were read, and what the bars are where there are none. */
  through?: string | null;
  basis?: string;
  /** A day asked for from outside the chart; `at` changes with every asking. */
  jump?: { date: string; at: number } | null;
}

export function MarketCandlestickChart({ bars: adjusted, symbol, formulas = NONE, tools, exDates = NO_EX, doubtfulDays, through, basis, jump = null }: Props): JSX.Element {
  const palette = useVNextChartPalette();
  const dates = useMemo(() => adjusted.map((bar) => bar.datetime.slice(0, 10)), [adjusted]);
  const { time, moved, latest, showLatest } = useTimeWindow(dates, { series: symbol, latest: YEAR });
  const [pointed, setPointed] = useState<number | null>(null);
  const [cursor, setCursor] = useState<number | null>(null);
  const [said, setSaid] = useState("");
  // after the keys or buttons, the crosshair follows the pointer to where it was last
  const point = useCallback((index: number | null) => { setPointed(index); if (index !== null) { setChosen(index); setCursor((last) => (last === null ? null : index)); } }, []);
  useEffect(() => { setCursor(null); setSaid(""); setChosen(null); }, [symbol]);

  const [raw, setRaw] = useState(false);
  const adjustable = useMemo(() => adjusted.some(restated), [adjusted]);
  const bars = useMemo(() => (raw && adjustable ? traded(adjusted) : adjusted), [adjusted, adjustable, raw]);
  // The scale is logarithmic over the whole history unless the reader has chosen.
  const [chosenLog, chooseLog] = useKept<boolean | null>("quantagent.stock.log.v1", null, (saved) => typeof saved === "boolean");
  const log = chosenLog ?? (!moved && latest === Number.POSITIVE_INFINITY);
  const [volumeWanted, wantVolume] = useKept<boolean>("quantagent.stock.volume.v1", true, (saved) => typeof saved === "boolean");
  const [offOf, hide] = useHiddenLines();
  const [chosen, setChosen] = useState<number | null>(null); // the last day the reader pointed at, for the phone's two buttons
  // no header or box speaks of a day that is not on the screen
  useEffect(() => {
    const held = (index: number | null): number | null => (index === null || (index >= time.start && index <= time.end) ? index : time.end);
    setPointed(held);
    setCursor(held);
    setChosen(held);
  }, [time.start, time.end]);
  const [settings, setSettings] = useState(false);
  const [switches, setSwitches] = useState("");

  // A formula on the price lies over the candles; every other one has a pane of its own under them.
  const found = useMemo(() => formulas.map((result) => placed(result, dates)), [formulas, dates]);
  const onPrice = useMemo(() => found.filter(({ result }) => result.onPrice), [found]);
  const under = useMemo(() => found.filter(({ result }) => !result.onPrice), [found]);
  // The formulas are computed on adjusted prices: over raw candles their lines and marks would stand in the wrong places.
  const drawnOnPrice = useMemo(() => (raw && adjustable ? [] : onPrice), [adjustable, onPrice, raw]);
  // A formula that draws the volume itself makes the page's own pane a second copy.
  const drawsVolume = under.find(({ result }) => result.lines.some((line) => line.drawn && line.styles.includes("VOLSTICK")));
  const volume = volumeWanted && !drawsVolume;
  const places = MOST_PANES - (volume ? 1 : 0);
  const shown = useMemo(() => under.slice(-places), [under, places]);
  const left = under.slice(0, under.length - shown.length);

  // The whole chart is on the first screen where the window is tall enough.
  const box = useRef<HTMLDivElement>(null);
  const [frame, setFrame] = useState({ room: 640, width: 0 });
  const measure = useCallback(() => {
    const element = box.current;
    if (!element) return;
    const next = { room: roomBelow(element), width: element.clientWidth };
    setFrame((last) => (Math.abs(last.room - next.room) < 2 && last.width === next.width ? last : next));
  }, []);
  useLayoutEffect(measure);
  useEffect(() => {
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [measure]);
  const narrow = frame.width > 0 && frame.width < 600;
  // Under a finger the titles hold values only, and the lines are switched by buttons of their own.
  const compact = narrow || matches("(pointer: coarse)");

  const span = time.end - time.start + 1;
  const wordsUpTo = narrow ? DENSE_NARROW : DENSE;
  const words = span <= wordsUpTo;
  const thin = span > CROWDED;

  /** How one value is named in a title, and how wide that is. */
  const named = (name: string): string => buttonName(name);
  const rows = (width: number, most: number): number => Math.min(most, Math.max(1, Math.ceil(width / Math.max((frame.width || 1139) - 8, 1))));
  /** A title holds the lines that are shown first; a few switched off follow them, many are left to the list. */
  const inTitle = (result: FormulaResult): FormulaResult["lines"] => {
    const off = offOf(result);
    const valued = result.lines.filter((line) => line.name);
    const hiddenOnes = valued.filter((line) => line.drawn && off.includes(line.name ?? ""));
    const shownOnes = valued.filter((line) => !hiddenOnes.includes(line));
    return compact || hiddenOnes.length > LONG ? shownOnes : [...shownOnes, ...hiddenOnes];
  };
  const entriesWide = (result: FormulaResult): number => inTitle(result).reduce((sum, line) => sum + wide(named(line.name ?? "")) + 80, 0);
  const line = compact ? 20 : 24;
  // the price's title may take three lines, a pane's two; what does not fit is in the box at the crosshair
  const head = line * rows(340 + drawnOnPrice.reduce((sum, { result }) => sum + entriesWide(result), 0), compact ? 4 : 3);
  const titles = shown.map(({ result }) => line * rows(wide(glossed(result.name)) + 90 + entriesWide(result), 2));
  const layout = chartLayout(frame.room, head, volume ? line : null, titles, compact);
  const layoutKey = [layout.height, layout.main.height, layout.main.head, ...layout.panes.map((pane) => pane.top)].join();

  // The kind of line tells the averages apart, the colour only helps. None is green or red: those are the candles.
  // A formula on the price draws its own averages.
  const averages = useMemo(() => (drawnOnPrice.length ? [] : ([[20, "solid", palette.series[0]], [60, "dashed", palette.series[1]], [120, "dotted", palette.text]] as const)
    .map(([days, type, color]) => ({ name: `MA${days}`, type, color, values: movingAverage(bars, days) }))), [bars, drawnOnPrice, palette]);

  /** What the formulas say of one day, a line for each: its name, its words and their side. */
  const marksOf = useCallback((day: number): string[] => found.flatMap(({ result, at }) => {
    if (raw && result.onPrice) return [];
    const mine = new Map<string, Side>();
    for (const mark of result.marks) if (at[mark.index] === day) mine.set(mark.ownerWord, sideOf(mark));
    return mine.size ? [t("{0}：{1}", glossed(result.name), [...mine].map(([word, side]) => t("{0}（{1}）", glossed(word), SIDES[side])).join(" · "))] : [];
  }), [found, raw]);

  const chart = useRef<EChartsType | null>(null);
  const covered = useCallback((word: { x: number; y: number; width: number; height: number }): boolean => {
    const drawnOn = chart.current;
    if (!drawnOn?.convertFromPixel) return false;
    const [from, to] = [word.x, word.x + word.width].map((x) => drawnOn.convertFromPixel({ xAxisIndex: 0 }, x) as number);
    for (let index = Math.max(0, Math.floor(from)); index <= Math.min(bars.length - 1, Math.ceil(to)); index += 1) {
      const [top, bottom] = [bars[index].high, bars[index].low].map((price) => drawnOn.convertToPixel({ yAxisIndex: 0 }, price) as number);
      if (top < word.y + word.height && bottom > word.y) return true;
    }
    return false;
  }, [bars]);

  const offKey = found.map(({ result }) => offOf(result).join()).join("|");
  const option = useMemo<EChartsOption>(() => {
    const grids = [layout.main, ...layout.panes];
    const first = volume ? 2 : 1;
    return {
      animation: false,
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "cross" },
        confine: true,
        // beside the crosshair's day, never over it, and above the status bar at the foot of the window
        position: (point: number[], _params: unknown, _element: unknown, _rect: unknown, size: { contentSize: number[]; viewSize: number[] }) => {
          const [width, height] = size.contentSize;
          const frame = box.current;
          const pane = frame?.closest(".vnext-workspace-pane")?.getBoundingClientRect();
          const foot = (pane?.bottom ?? window.innerHeight) - (frame?.getBoundingClientRect().top ?? 0);
          const left = point[0] + 20 + width > size.viewSize[0] ? point[0] - 20 - width : point[0] + 20;
          return [Math.max(0, left), Math.max(0, Math.min(point[1] + 16, foot - height - 4))];
        },
        ...(narrow ? {} : { extraCssText: "max-width:460px;white-space:normal" }),
        // On a narrow screen a box would cover the candles: the chart keeps the crosshair and the day is read under it.
        showContent: !narrow,
        formatter: (params: unknown) => {
          const list = Array.isArray(params) ? params as Array<Record<string, unknown>> : [];
          const item = list[0];
          const named = typeof item?.axisValue === "string" ? dates.indexOf(item.axisValue) : -1;
          const dataIndex = named >= 0 ? named : typeof item?.dataIndex === "number" ? item.dataIndex : -1;
          const bar = bars[dataIndex];
          if (!bar) return "";
          const previous = dataIndex > 0 ? bars[dataIndex - 1].close : null;
          const change = previous && previous !== 0 ? bar.close / previous - 1 : null;
          const ex = exDates.find((event) => event.date === dates[dataIndex]);
          // prices, volume and the values stand in the rows above the panes
          return tooltipLines(bar.datetime.slice(0, 10), [
            t("涨跌 {0}", change === null ? "—" : `${signed(change * 100)}%`),
            ...(ex ? [announced(ex)] : []),
            ...(doubtfulDays?.includes(dates[dataIndex]) ? [t("收盘快照把这一天的记录标为存疑")] : []),
            ...marksOf(dataIndex),
          ]);
        },
      },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: grids.map(({ top, height }) => ({ left: 56, right: 48, top, height })),
      // The date stands in the tooltip; at the crosshair it would stand there twice more.
      xAxis: grids.map((_, index) => ({
        type: "category" as const, data: dates, splitLine: { show: false }, axisPointer: { label: { show: false } },
        ...(index ? { gridIndex: index, axisLabel: { show: false } } : {}),
      })),
      yAxis: [
        priceAxis(log, room(drawnOnPrice.map(({ result }) => result), words), layout.main.height),
        ...(volume ? [{ min: 0, gridIndex: 1, splitNumber: 2, axisLabel: { showMaxLabel: false, formatter: compactFigure } }] : []),
        ...shown.map(({ result }, index) => {
          const { axisLabel, ...kept } = ends(room([result], words && !narrow), layout.panes[index + (volume ? 1 : 0)].height);
          return { gridIndex: index + first, splitNumber: 2, axisLabel: { formatter: compactFigure, showMaxLabel: false, ...axisLabel }, ...kept };
        }),
        // a scale of its own for the signs of the ex-dates, which stand on the dates whatever the prices are
        ...(exDates.length ? [{ min: 0, max: 1, show: false, axisPointer: { show: false } }] : []),
      ],
      series: [
        {
          name: t("K线"),
          type: "candlestick",
          z: 3, // over the lines
          data: bars.map((bar) => [bar.open, bar.close, bar.low, bar.high]),
          // Hollow when it rose, filled when it fell: usual in China, and readable without the colours.
          itemStyle: { color: palette.surface, color0: palette.negative, borderColor: palette.positive, borderColor0: palette.negative },
        },
        ...averages.map(({ name, type, color, values }) => ({
          name, type: "line" as const, data: values, showSymbol: false, color, lineStyle: { width: thin ? 1 : 1.6, type }, z: 2,
          // A line height of its own: ECharts would measure one before the Chinese font is there, and print the names over each other.
          endLabel: { show: true, formatter: "{a}", color: palette.text, distance: 4, lineHeight: 16 }, labelLayout: { moveOverlap: "shiftY" as const },
        })),
        ...(volume ? [{
          name: t("成交量"),
          type: "bar",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: bars.map((bar) => ({ value: bar.volume ?? null, itemStyle: bar.close >= bar.open ? { color: palette.surface, borderColor: palette.positive } : { color: palette.negative } })),
        }] : []),
        ...drawnOnPrice.flatMap((one) => formulaSeries(one, bars, palette, 0, { words, thin, hidden: offOf(one.result), positive: log, covered })),
        ...shown.flatMap((one, index) => formulaSeries(one, bars, palette, index + first, { words: words && !narrow, thin, hidden: offOf(one.result) })),
        ...(exDates.length ? [{
          name: t("除权除息"), type: "scatter" as const, z: 7, xAxisIndex: 0, yAxisIndex: grids.length,
          data: exDates.flatMap(({ date }) => (dates.includes(date) ? [[dates.indexOf(date), 0]] : [])),
          symbol: "circle", symbolSize: 16, symbolOffset: [0, "-50%"],
          itemStyle: { color: palette.surface, borderColor: palette.text, borderWidth: 1 },
          label: { show: true, position: "inside" as const, formatter: t("除"), fontSize: 12, color: palette.text },
        }] : []),
      ],
    } as EChartsOption;
    // offOf is made anew on every render from what is kept; layoutKey stands for the layout
  }, [averages, bars, compact, covered, dates, doubtfulDays, drawnOnPrice, exDates, layoutKey, log, marksOf, narrow, palette, shown, thin, volume, words, offKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const last = bars.length - 1;
  const inWindow = (index: number | null): index is number => index !== null && index >= time.start && index <= time.end;
  // under a finger the day stays where it was touched; elsewhere it goes with the pointer
  const day = pointed !== null && bars[pointed] ? pointed : compact && inWindow(chosen) ? chosen : inWindow(cursor) ? cursor : time.end;

  /** The values of one day in words, for a reader who cannot see the chart. */
  const spoken = (index: number): string => {
    const bar = bars[index];
    const lines = [...drawnOnPrice, ...shown].flatMap((one) => one.result.lines
      .filter((line) => line.drawn && line.name && !offOf(one.result).includes(line.name))
      .map((line) => `${glossed(line.name ?? "")} ${figure(onBars(line.values, one, bars.length)[index])}`));
    return [dates[index], t("开 {0}　高 {1}", formatNumber(bar.open), formatNumber(bar.high)), t("低 {0}　收 {1}", formatNumber(bar.low), formatNumber(bar.close)),
      ...marksOf(index), ...lines].join(t("，"));
  };

  /** The crosshair a session on, the window pulled along at its edge, and the day said. */
  const moveTo = (next: number): void => {
    const width = time.end - time.start;
    if (next < time.start) time.onMove({ start: next, end: next + width });
    else if (next > time.end) time.onMove({ start: next - width, end: next });
    setPointed(null);
    setCursor(next);
    setChosen(next);
    setSaid(spoken(next));
  };

  // Left and right move the crosshair a day at a time; with Shift they move the window.
  const onKeyDown = (event: KeyboardEvent<HTMLElement>): void => {
    const step = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
    if (!step || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey || !bars.length) {
      time.onKeyDown(event);
      return;
    }
    event.preventDefault();
    moveTo(Math.min(last, Math.max(0, day + step)));
  };

  /** Everything of one day as names and values, its signals first: what a narrow screen shows under the chart. */
  const readout = (index: number): Array<[string, string] | [string]> => {
    const bar = bars[index];
    const previous = index > 0 ? bars[index - 1].close : null;
    const change = previous ? bar.close / previous - 1 : null;
    const ex = exDates.find((event) => event.date === dates[index]);
    return [
      ...found.flatMap(({ result, at }): Array<[string, string]> => {
        if (raw && result.onPrice) return [];
        const mine = new Map(result.marks.filter((mark) => at[mark.index] === index).map((mark) => [mark.ownerWord, sideOf(mark)]));
        return mine.size ? [[buttonName(result.name), [...mine].map(([word, side]) => t("{0}（{1}）", glossed(word), SIDES[side])).join(" · ")]] : [];
      }),
      ...(ex ? [[announced(ex)] as [string]] : []),
      ...(doubtfulDays?.includes(dates[index]) ? [[t("收盘快照把这一天的记录标为存疑")] as [string]] : []),
      [t("开盘"), formatNumber(bar.open)], [t("最高"), formatNumber(bar.high)], [t("最低"), formatNumber(bar.low)], [t("收盘"), formatNumber(bar.close)],
      [t("涨跌幅"), change === null ? "—" : `${signed(change * 100)}%`],
      [restated(bar) ? t("成交量（股，复权后）") : t("成交量（股）"), formatNumber(bar.volume, 0)],
      [t("成交额（元）"), formatAmount(bar.amount)],
      ...averages.map(({ name, values }): [string, string] => [name, figure(values[index])]),
      ...[...drawnOnPrice, ...shown].flatMap((one): Array<[string, string] | [string]> => [
        [buttonName(one.result.name)],
        ...one.result.lines.filter((line) => line.name && !offOf(one.result).includes(line.name))
          .map((line): [string, string] => [buttonName(line.name ?? ""), figure(onBars(line.values, one, bars.length)[index])]),
      ]),
    ];
  };

  // A value that does not fit in its title is left out of it, not cut in half: a narrow screen reads it under the chart.
  useLayoutEffect(() => {
    for (const title of box.current?.querySelectorAll<HTMLElement>(".kline-title") ?? []) {
      for (const item of title.querySelectorAll<HTMLElement>(":scope > *:not(.kline-of), :scope > .kline-of > *")) {
        item.style.visibility = compact && item.offsetTop + item.offsetHeight > title.clientHeight + 1 ? "hidden" : "";
      }
    }
  });

  /** The window around a day, with the crosshair on it; a day without a session stands for the one before it. */
  const jumpTo = (date: string): number => {
    let index = 0;
    for (let at = 0; at < dates.length && dates[at] <= date; at += 1) index = at;
    const width = time.end - time.start;
    const start = Math.min(Math.max(0, index - Math.floor(width / 2)), Math.max(0, last - width));
    time.onMove({ start, end: start + width });
    setPointed(null);
    setCursor(index);
    setChosen(index);
    setSaid(spoken(index));
    return index;
  };
  useEffect(() => {
    if (!jump) return;
    jumpTo(jump.date);
    box.current?.scrollIntoView?.({ block: "start" });
  }, [jump?.at]); // eslint-disable-line react-hooks/exhaustive-deps

  // While the date field has the focus it holds only what is typed there: going to a day halfway, or writing over the
  // field, would read the next keys as part of another date. It goes on Enter and on leaving, once; and at once when
  // no key was pressed, which is a day picked in the calendar.
  const [held, setHeld] = useState<string | null>(null);
  const typing = useRef({ went: "", keys: false });
  const go = (wanted: string): void => {
    if (!WHOLE_DATE.test(wanted) || wanted === typing.current.went) return;
    const index = jumpTo(wanted);
    typing.current.went = dates[index];
    setHeld((now) => (now === null ? null : dates[index]));
  };
  const dateInput = (
    <input type="date" className="kline-date" aria-label={t("跳到某一天")} min={dates[0]} max={dates[last]} value={held ?? dates[day] ?? ""}
      onFocus={() => { typing.current = { went: dates[day] ?? "", keys: false }; setHeld(dates[day] ?? ""); }}
      onPointerDown={() => { typing.current.keys = false; }}
      onKeyDown={(event) => {
        if (event.key === "Tab") return;
        typing.current.keys = true;
        if (event.key !== "Enter") return;
        typing.current.went = ""; // asked for by hand: also the day it went to before, when the pointer has moved on since
        // a date left half written gives way to the day that is shown
        if (WHOLE_DATE.test(event.currentTarget.value)) go(event.currentTarget.value);
        else setHeld(dates[day] ?? "");
      }}
      onChange={(event) => {
        setHeld(event.target.value);
        if (!typing.current.keys) go(event.target.value);
      }}
      onBlur={(event) => { go(event.currentTarget.value); setHeld(null); }} />
  );
  const waits = held !== null && held !== (dates[day] ?? "");
  const dateField = (
    <span className="kline-date-box">
      {dateInput}
      {waits ? <small role="status">{WHOLE_DATE.test(held) ? t("按回车跳到这一天") : t("把日期写完，再按回车")}</small> : null}
    </span>
  );

  const swatch = (one: (typeof found)[number], line: FormulaResult["lines"][number]): ReactNode =>
    <Sample color={lineColor(line, palette)} kind={lineKinds(one.result, palette).get(line.name ?? "") ?? "solid"} />;
  /** A button that takes a line off the chart or puts it back. */
  const toggle = (one: (typeof found)[number], line: FormulaResult["lines"][number], children: ReactNode): ReactNode => {
    const name = line.name ?? "";
    const off = offOf(one.result);
    return (
      <button key={name} type="button" aria-pressed={!off.includes(name)} onClick={() => hide(one.result.name, off.includes(name) ? off.filter((other) => other !== name) : [...off, name])}>
        {swatch(one, line)}{children}
      </button>
    );
  };
  /** One entry of a title: a value of the day. */
  const entry = (one: (typeof found)[number], line: FormulaResult["lines"][number]): ReactNode => {
    const name = line.name ?? "";
    const value = <><span title={named(name) === name ? undefined : name}>{named(name)}</span> <b>{figure(onBars(line.values, one, bars.length)[day])}</b></>;
    // a value that is not drawn, or the bars of a pane, have nothing to switch off
    if (!line.drawn || isBars(line)) return <span key={name}>{value}</span>;
    if (!compact) return toggle(one, line, value);
    return offOf(one.result).includes(name) ? null : <span key={name}>{swatch(one, line)} {value}</span>;
  };
  const wordsOf = (one: (typeof found)[number]): ReactNode => {
    const at = one.at.indexOf(day);
    const mine = new Map(one.result.marks.filter((mark) => mark.index === at).map((mark) => [mark.ownerWord, sideOf(mark)]));
    return [...mine].map(([word, side]) => <strong key={word} data-side={side}>{glossed(word)}</strong>);
  };
  const title = (place: Pane, label: string, children: ReactNode): JSX.Element => (
    <div className="kline-title" role="group" aria-label={label} style={{ top: place.title, height: place.head, lineHeight: `${line}px` }}>{children}</div>
  );
  const bar = bars[day];

  const presets = [...drawnOnPrice, ...shown].map((one) => {
        const { result } = one;
        const lines = result.lines.filter((line) => line.drawn && line.name && !isBars(line));
        const names = lines.map((line) => line.name ?? "");
        const off = offOf(result);
        // on a phone the buttons of the lines stand in the chart's settings, so that the chart begins on the first screen
        const offered = !compact || settings;
        const switchable = offered && names.length > 0 && (compact || off.length > LONG);
        const key = result.ownerCaptions.filter(namesColours);
        if (!(offered && names.length > MANY) && !switchable && !key.length) return null;
        const main = MAIN_LINES[result.name];
        const same = (those: string[]): boolean => those.length === off.length && those.every((name) => off.includes(name));
        const presets: Array<[string, string[]]> = [
          [t("全部线"), []],
          ...(main ? [[t("主要线"), names.filter((name) => !main.includes(name))] as [string, string[]]] : []),
          [result.onPrice ? t("只看K线和买卖点") : t("只看柱和买卖点"), names],
        ];
        return (
          <div key={result.name} className="kline-presets" role="group" aria-label={t("{0} 的线", glossed(result.name))}>
            {offered ? <b>{compact ? result.name : glossed(result.name)}</b> : null}
            {offered && names.length > MANY ? presets.map(([label, those]) => (
              <button key={label} type="button" className="atlas-action" aria-pressed={same(those)} onClick={() => hide(result.name, those)}>{label}</button>
            )) : null}
            {switchable ? <button type="button" className="atlas-action" aria-expanded={switches === result.name} onClick={() => setSwitches(switches === result.name ? "" : result.name)}>{t("逐条开关线")}</button> : null}
            {switchable && switches === result.name ? <span className="kline-switches">{lines.map((line) => toggle(one, line, <span>{line.name}</span>))}</span> : null}
            {key.map((caption) => <Caption key={caption} text={caption} palette={palette} />)}
          </div>
        );
      });
  // on a narrow screen the colour key stands below the chart, so that the price begins higher
  const below = narrow && !settings;

  return (
    <div className="kline">
      <div className="kline-toolbar">
        {tools}
        <div className="kline-range" role="group" aria-label={t("K 线区间")}>
          {RANGES.map(([label, sessions]) => (
            <button key={sessions} type="button" className="atlas-action" aria-pressed={!moved && latest === sessions} onClick={() => showLatest(sessions)}>{label}</button>
          ))}
          {moved ? <span aria-live="polite">{t("{0} 至 {1}，{2} 根", dates[time.start], dates[time.end], span)}</span> : null}
          {narrow ? null : dateField}
          {compact ? <button type="button" className="atlas-action" aria-expanded={settings} onClick={() => setSettings(!settings)}>{t("图表设置")}</button> : null}
          {!compact || settings ? (
            <>
              {adjustable ? (
                <span role="group" aria-label={t("价格口径")}>
                  <button type="button" className="atlas-action" aria-pressed={!raw} onClick={() => setRaw(false)}>{t("前复权")}</button>
                  <button type="button" className="atlas-action" aria-pressed={raw} onClick={() => setRaw(true)}>{t("不复权")}</button>
                </span>
              ) : null}
              <span role="group" aria-label={t("价格坐标")}>
                <button type="button" className="atlas-action" aria-pressed={!log} onClick={() => chooseLog(false)}>{t("普通坐标")}</button>
                <button type="button" className="atlas-action" aria-pressed={log} onClick={() => chooseLog(true)}>{t("对数坐标")}</button>
              </span>
              <button type="button" className="atlas-action" aria-pressed={volume} disabled={!!drawsVolume} title={drawsVolume ? t("{0} 自己画了成交量", glossed(drawsVolume.result.name)) : undefined} onClick={() => wantVolume(!volumeWanted)}>{t("成交量副图")}</button>
            </>
          ) : null}
        </div>
      </div>
      {below ? null : presets}
      {raw && onPrice.length ? <p className="formula-hint">{t("不复权时不画主图指标的线和标记：公式是在前复权价上算的。")}</p> : null}
      {left.length ? (
        <p className="formula-hint">{t("副图只放得下 {0} 个。现在没有显示：{1}；关掉一个指标或成交量副图就能换上。", MOST_PANES, left.map(({ result }) => glossed(result.name)).join(t("、")))}</p>
      ) : null}
      {formulas.length ? <p className="kline-proof">{t("这些信号能不能赚钱，还没有人检验过。带“回测”二字的是公式自己的标记，不是回测结果。")}</p> : null}
      {narrow && bar ? (
        <div className="kline-step" role="group" aria-label={t("逐日移动十字线")}>
          <button type="button" className="atlas-action" aria-label={t("前一天")} disabled={day <= 0} onClick={() => moveTo(day - 1)}>◀</button>
          {dateField}
          <button type="button" className="atlas-action" aria-label={t("后一天")} disabled={day >= last} onClick={() => moveTo(day + 1)}>▶</button>
        </div>
      ) : null}
      <div className="kline-box" ref={box} style={{ height: layout.height }}>
        <EChart
          option={option}
          className="kline-chart"
          style={{ height: layout.height }}
          ariaLabel={formulas.length
            ? t("{0} K 线、成交量与指标 {1}", symbol, formulas.map(({ name }) => name).join(t("、")))
            : t("{0} K 线、成交量与 MA20、MA60、MA120", symbol)}
          keys={t("左右键逐根移动十字线，Shift 加左右键平移，加减号缩放，End 最新，Home 全部")}
          time={{ ...time, onKeyDown }}
          cursor={pointed === null && inWindow(cursor) ? cursor : null}
          onPointer={point}
          handle={chart}
        />
        {bar ? title(layout.main, t("{0} 的主图数值", dates[day]), (
          <>
            {narrow ? null : <span>{dates[day]}</span>}
            <span>{t("开 {0}　高 {1}", formatNumber(bar.open), formatNumber(bar.high))}</span>
            <span>{t("低 {0}　收 {1}", formatNumber(bar.low), formatNumber(bar.close))}</span>
            {averages.map(({ name, values }) => <span key={name}>{name} <b>{figure(values[day])}</b></span>)}
            {drawnOnPrice.map((one) => (
              <span key={one.result.name} className="kline-of">{wordsOf(one)}{inTitle(one.result).map((line) => entry(one, line))}</span>
            ))}
          </>
        )) : null}
        {bar && volume ? title(layout.panes[0], t("{0} 的成交量", dates[day]), <span>{restated(bar) ? t("成交量（股，复权后）") : t("成交量（股）")} <b>{figure(bar.volume ?? null)}</b></span>) : null}
        {bar ? shown.map((one, index) => (
          <div key={one.result.name}>
            {title(layout.panes[index + (volume ? 1 : 0)], t("{0} 的 {1} 数值", dates[day], glossed(one.result.name)), (
              <>
                <span><b>{glossed(one.result.name)}</b>{one.result.estimate ? <em className="kline-estimate">{t("估算")}</em> : null}</span>
                {one.result.lines.some((line) => line.styles.includes("VOLSTICK")) ? <small>{t("单位：手")}</small> : null}
                {raw && adjustable ? <small>{t("按前复权价计算")}</small> : null}
                {wordsOf(one)}
                {inTitle(one.result).map((line) => entry(one, line))}
              </>
            ))}
          </div>
        )) : null}
      </div>
      {narrow && bar ? (
        <div className="kline-readout" role="group" aria-label={t("{0} 的数值", dates[day])}>
          <b className="kline-readout-day">{dates[day]}</b>
          <dl>
            {readout(day).map(([name, value], index) => (value === undefined
              ? <dt key={`${index}|${name}`} className="kline-readout-head">{name}</dt>
              : <div key={`${index}|${name}`}><dt>{name}</dt><dd>{value}</dd></div>))}
          </dl>
        </div>
      ) : compact && !narrow && chosen !== null && bars[day] ? (
        <div className="kline-step" role="group" aria-label={t("逐日移动十字线")}>
          <button type="button" className="atlas-action" disabled={day <= 0} onClick={() => moveTo(day - 1)}>{t("前一天")}</button>
          <span>{dates[day]}</span>
          <button type="button" className="atlas-action" disabled={day >= last} onClick={() => moveTo(day + 1)}>{t("后一天")}</button>
        </div>
      ) : null}
      {/* what a formula says of itself stands under the chart: the lines above it push the panes off the first screen */}
      {[...drawnOnPrice, ...shown].flatMap(({ result }) => result.ownerCaptions.filter((caption) => !namesColours(caption))
        .map((caption) => <p key={`${result.name}|${caption}`} className="formula-hint">{captionText(caption)}</p>))}
      {below ? presets : null}
      <div className="sr-only" aria-live="polite">{said}</div>
      <p className="formula-hint"><span>{!through ? basis
        : raw && adjustable ? t("本机保存的历史，图上是不复权的成交价；复权因子读到 {0}", through) : t("本机保存的历史，前复权，复权因子读到 {0}", through)}</span></p>
      <p className="formula-hint">
        {t("滚轮只缩放，左键拖拽只平移。键盘：←→ 逐根移动十字线，Shift+←→ 平移，+− 缩放，End 最新，Home 全部。")}
        {formulas.length ? <>{gap}{t("箭头朝上是买，朝下是卖，菱形是状态。窗口超过 {0} 根时不写字，只画箭头；下面的列表写全。", wordsUpTo)}</> : null}
        {drawnOnPrice.length ? <>{gap}{t("主图指标打开时不画页面自带的均线。")}</> : null}
      </p>
    </div>
  );
}
