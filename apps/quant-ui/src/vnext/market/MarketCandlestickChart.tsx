import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import type { EChartsOption } from "echarts";
import type { KlineBar } from "../../api/types";
import { EChart } from "../../components/EChart";
import { tooltipLines } from "../../components/tooltip";
import { useTimeWindow } from "../../hooks/useTimeWindow";
import { formatAmount, formatCompact, formatNumber, signed } from "../../utils/format";
import { useVNextChartPalette, type VNextChartPalette } from "../theme";
import { chartLayout, MOST_PANES, type Pane } from "./chartLayout";
import { formulaSeries, isBars, lineColor, onBars, placed } from "./formulaSeries";
import { CAPTION_COLORS, formulaColor, glossed, MAIN_LINES, sideOf, useHiddenLines, useKept, type FormulaResult, type Side } from "./formulas";
import { gap, locale, t } from "../../i18n";

/** Preset ranges, in trading sessions counted back from the latest bar. */
const YEAR = 250;
const RANGES: Array<[string, number]> = [[t("60 日"), 60], [t("120 日"), 120], [t("1 年"), YEAR], [t("全部"), Number.POSITIVE_INFINITY]];
/** With more days than this in the window the words of the marks would cover each other and the candles. */
const DENSE = 260;
/** With more than this every line is one pixel. */
const CROWDED = 1500;
/** A formula with more lines than this offers to show fewer. */
const MANY = 8;
const NONE: FormulaResult[] = [];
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

const compact = (value: number): string => new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 1 }).format(value);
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

/** The price axis. Marks of a formula stand under and over the candles, so room is kept for them: without it the words
 *  of a buy mark at the lowest price fall on the dates. */
function priceAxis(log: boolean, marked: boolean, height: number) {
  type Extent = { min: number; max: number };
  // two lines of words and an arrow take about 44 px: a larger share of a low pane
  const below = marked ? Math.min(0.3, Math.max(0.14, 44 / Math.max(height - 60, 100))) : 0;
  const above = marked ? 0.1 : 0;
  const ends = { showMinLabel: false, showMaxLabel: false };
  if (log) {
    return {
      type: "log" as const, splitArea: { show: false },
      min: ({ min, max }: Extent) => min * 0.97 / (max / min) ** below,
      max: ({ min, max }: Extent) => max * 1.03 * (max / min) ** above,
      axisLabel: { formatter: (value: number) => formatNumber(value), ...(marked ? ends : {}) },
    };
  }
  if (!marked) return { scale: true, splitArea: { show: false } };
  return {
    scale: true, splitArea: { show: false }, axisLabel: ends,
    min: ({ min, max }: Extent) => Math.max(0, min - (max - min) * below),
    max: ({ min, max }: Extent) => max + (max - min) * above,
  };
}

const matches = (media: string): boolean => typeof window.matchMedia === "function" && window.matchMedia(media).matches;

/** A formula's comment as the owner wrote it; where it names the colours of the candles, a square of each stands by it. */
function Caption({ text, palette }: { text: string; palette: VNextChartPalette }): JSX.Element {
  const parts = text.split(/([\s/]+)/);
  if (parts.filter((part) => CAPTION_COLORS[part.charAt(0)]).length < 2) return <small>{text}</small>;
  return (
    <small className="kline-key">{parts.map((part, index) => {
      const color = CAPTION_COLORS[part.charAt(0)];
      return color
        ? <span key={index} title={glossed(part.slice(1))}><i aria-hidden="true" style={{ background: formulaColor(color, palette) }} />{part}</span>
        : part;
    })}</small>
  );
}

export function MarketCandlestickChart({ bars: adjusted, symbol, formulas = NONE, tools }: { bars: KlineBar[]; symbol: string; formulas?: FormulaResult[]; tools?: ReactNode }): JSX.Element {
  const palette = useVNextChartPalette();
  const dates = useMemo(() => adjusted.map((bar) => bar.datetime.slice(0, 10)), [adjusted]);
  const { time, moved, latest, showLatest } = useTimeWindow(dates, { series: symbol, latest: YEAR });
  const [pointed, setPointed] = useState<number | null>(null);
  const [cursor, setCursor] = useState<number | null>(null);
  const [said, setSaid] = useState("");
  const point = useCallback((index: number | null) => setPointed(index), []);
  useEffect(() => { setCursor(null); setSaid(""); }, [symbol]);

  const [raw, setRaw] = useState(false);
  const adjustable = useMemo(() => adjusted.some(restated), [adjusted]);
  const bars = useMemo(() => (raw && adjustable ? traded(adjusted) : adjusted), [adjusted, adjustable, raw]);
  // The scale is logarithmic over the whole history unless the reader has chosen.
  const [chosenLog, chooseLog] = useKept<boolean | null>("quantagent.stock.log.v1", null, (saved) => typeof saved === "boolean");
  const log = chosenLog ?? (!moved && latest === Number.POSITIVE_INFINITY);
  const [volumeWanted, wantVolume] = useKept<boolean>("quantagent.stock.volume.v1", true, (saved) => typeof saved === "boolean");
  const [hidden, hide] = useHiddenLines();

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
  const row = matches("(pointer: coarse)") ? 44 : 24;
  const entries = drawnOnPrice.reduce((sum, { result }) => sum + result.lines.filter((line) => line.drawn && line.name).length, 0);
  // three lines of a long legend; on a touch screen one, moved sideways
  const head = row === 24 ? row * Math.min(3, Math.max(1, Math.ceil(entries / 9))) : row;
  const panes = (volume ? 1 : 0) + shown.length;
  const layout = useMemo(() => chartLayout(frame.room, panes, head, row), [frame.room, head, panes, row]);

  const span = time.end - time.start + 1;
  const words = span <= DENSE;
  const thin = span > CROWDED;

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

  const option = useMemo<EChartsOption>(() => {
    const grids = [layout.main, ...layout.panes];
    const first = volume ? 2 : 1;
    return {
      animation: false,
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "cross" },
        confine: true,
        // On a phone it would cover the day it describes: pinned to the top edge instead.
        ...(narrow ? { position: () => [0, 0], extraCssText: "width:100%;box-sizing:border-box;white-space:normal" } : {}),
        formatter: (params: unknown) => {
          const list = Array.isArray(params) ? params as Array<Record<string, unknown>> : [];
          const item = list[0];
          const named = typeof item?.axisValue === "string" ? dates.indexOf(item.axisValue) : -1;
          const dataIndex = named >= 0 ? named : typeof item?.dataIndex === "number" ? item.dataIndex : -1;
          const bar = bars[dataIndex];
          if (!bar) return "";
          const previous = dataIndex > 0 ? bars[dataIndex - 1].close : null;
          const change = previous && previous !== 0 ? bar.close / previous - 1 : null;
          return tooltipLines(bar.datetime.slice(0, 10), [
            t("开 {0}　高 {1}", formatNumber(bar.open), formatNumber(bar.high)),
            t("低 {0}　收 {1}", formatNumber(bar.low), formatNumber(bar.close)),
            t("涨跌 {0}", change === null ? "—" : `${signed(change * 100)}%`),
            restated(bar) ? t("成交量 {0} 股（复权后）", formatNumber(bar.volume, 0)) : t("成交量 {0} 股", formatNumber(bar.volume, 0)),
            t("成交额 {0}元", formatAmount(bar.amount)),
            ...marksOf(dataIndex),
            ...(averages.length ? [averages.map(({ name, values }) => `${name} ${values[dataIndex] === null ? "—" : formatNumber(values[dataIndex])}`).join("  ")] : []),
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
        priceAxis(log, drawnOnPrice.some(({ result }) => result.marks.length > 0), layout.main.height),
        ...(volume ? [{ min: 0, gridIndex: 1, splitNumber: 2, axisLabel: { showMaxLabel: false, formatter: compact } }] : []),
        // room above the values for the arrows and words of the marks
        ...shown.map(({ result }, index) => ({
          gridIndex: index + first, splitNumber: 2, axisLabel: { formatter: compact, showMaxLabel: false },
          ...(result.marks.length ? { max: ({ min, max }: { min: number; max: number }) => max + (max - Math.min(0, min)) * 0.4 } : {}),
        })),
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
        ...drawnOnPrice.flatMap((one) => formulaSeries(one, bars, palette, 0, { words, thin, hidden: hidden[one.result.name], positive: log })),
        ...shown.flatMap((one, index) => formulaSeries(one, bars, palette, index + first, { words, thin, hidden: hidden[one.result.name] })),
      ],
    } as EChartsOption;
  }, [averages, bars, dates, drawnOnPrice, hidden, layout, log, marksOf, narrow, palette, shown, thin, volume, words]);

  const last = bars.length - 1;
  const inWindow = (index: number | null): index is number => index !== null && index >= time.start && index <= time.end;
  const day = pointed !== null && bars[pointed] ? pointed : inWindow(cursor) ? cursor : time.end;

  /** The values of one day in words, for a reader who cannot see the chart. */
  const spoken = (index: number): string => {
    const bar = bars[index];
    const lines = [...drawnOnPrice, ...shown].flatMap((one) => one.result.lines
      .filter((line) => line.drawn && line.name && !hidden[one.result.name]?.includes(line.name))
      .map((line) => `${glossed(line.name ?? "")} ${figure(onBars(line.values, one, bars.length)[index])}`));
    return [dates[index], t("开 {0}　高 {1}", formatNumber(bar.open), formatNumber(bar.high)), t("低 {0}　收 {1}", formatNumber(bar.low), formatNumber(bar.close)),
      ...marksOf(index), ...lines].join(t("，"));
  };

  // Left and right move the crosshair a day at a time and pull the window along; with Shift they move the window.
  const onKeyDown = (event: KeyboardEvent<HTMLElement>): void => {
    const step = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
    if (!step || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey || !bars.length) {
      time.onKeyDown(event);
      return;
    }
    event.preventDefault();
    const next = Math.min(last, Math.max(0, day + step));
    const width = time.end - time.start;
    if (next < time.start) time.onMove({ start: next, end: next + width });
    else if (next > time.end) time.onMove({ start: next - width, end: next });
    setPointed(null);
    setCursor(next);
    setSaid(spoken(next));
  };

  /** One entry of a title line: a line's name and value of the day; pressing it takes the line off the chart or puts it back. */
  const entry = (one: (typeof found)[number], line: FormulaResult["lines"][number]): ReactNode => {
    const name = line.name ?? "";
    const off = hidden[one.result.name] ?? [];
    // a long legend keeps the owner's names; the meaning is on the name itself and in the formula's card
    const long = one.result.onPrice && entries > MANY;
    const value = <><span title={long ? glossed(name) : undefined}>{long ? name : glossed(name)}</span> <b>{figure(onBars(line.values, one, bars.length)[day])}</b></>;
    // a value that is not drawn, or the bars of a pane, have nothing to switch off
    if (!line.drawn || isBars(line)) return <span key={name}>{value}</span>;
    return (
      <button key={name} type="button" aria-pressed={!off.includes(name)} onClick={() => hide(one.result.name, off.includes(name) ? off.filter((other) => other !== name) : [...off, name])}>
        <i aria-hidden="true" data-kind={line.styles.includes("POINTDOT") ? "dotted" : undefined} style={{ color: lineColor(line, palette) }} />{value}
      </button>
    );
  };
  const wordsOf = (one: (typeof found)[number]): ReactNode => {
    const at = one.at.indexOf(day);
    const mine = new Map(one.result.marks.filter((mark) => mark.index === at).map((mark) => [mark.ownerWord, sideOf(mark)]));
    return [...mine].map(([word, side]) => <strong key={word} data-side={side}>{glossed(word)}</strong>);
  };
  const title = (place: Pane, height: number, label: string, children: ReactNode): JSX.Element => (
    <div className="kline-title" data-pane={place.title ? "under" : "price"} role="group" aria-label={label} style={{ top: place.title, height }}>{children}</div>
  );
  const bar = bars[day];

  return (
    <div className="kline">
      <div className="kline-toolbar">
        {tools}
        <div className="kline-range" role="group" aria-label={t("K 线区间")}>
          {RANGES.map(([label, sessions]) => (
            <button key={sessions} type="button" className="atlas-action" aria-pressed={!moved && latest === sessions} onClick={() => showLatest(sessions)}>{label}</button>
          ))}
          {moved ? <span aria-live="polite">{t("{0} 至 {1}，{2} 根", dates[time.start], dates[time.end], span)}</span> : null}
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
        </div>
      </div>
      {[...drawnOnPrice, ...shown].map(({ result }) => {
        const lines = result.lines.filter((line) => line.drawn && line.name && !isBars(line)).map((line) => line.name ?? "");
        if (lines.length <= MANY && !result.ownerCaptions.length) return null;
        const off = hidden[result.name] ?? [];
        const main = MAIN_LINES[result.name];
        const same = (names: string[]): boolean => names.length === off.length && names.every((name) => off.includes(name));
        const presets: Array<[string, string[]]> = [
          [t("全部线"), []],
          ...(main ? [[t("主要线"), lines.filter((name) => !main.includes(name))] as [string, string[]]] : []),
          [result.onPrice ? t("只看K线和买卖点") : t("只看柱和买卖点"), lines],
        ];
        return (
          <div key={result.name} className="kline-presets" role="group" aria-label={t("{0} 的线", glossed(result.name))}>
            <span className="kline-row">
              <b>{glossed(result.name)}</b>
              {lines.length > MANY ? presets.map(([label, names]) => (
                <button key={label} type="button" className="atlas-action" aria-pressed={same(names)} onClick={() => hide(result.name, names)}>{label}</button>
              )) : null}
            </span>
            {result.ownerCaptions.map((caption) => <Caption key={caption} text={caption} palette={palette} />)}
          </div>
        );
      })}
      {raw && onPrice.length ? <p className="formula-hint">{t("不复权时不画主图指标的线和标记：公式是在前复权价上算的。")}</p> : null}
      {left.length ? (
        <p className="formula-hint">{t("副图只放得下 {0} 个。现在没有显示：{1}；关掉一个指标或成交量副图就能换上。", MOST_PANES, left.map(({ result }) => glossed(result.name)).join(t("、")))}</p>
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
        />
        {bar ? title(layout.main, head, t("{0} 的主图数值", dates[day]), (
          <>
            <span>{dates[day]}</span>
            <span>{t("开 {0}　高 {1}", formatNumber(bar.open), formatNumber(bar.high))}</span>
            <span>{t("低 {0}　收 {1}", formatNumber(bar.low), formatNumber(bar.close))}</span>
            {averages.map(({ name, values }) => <span key={name}>{name} <b>{figure(values[day])}</b></span>)}
            {drawnOnPrice.map((one) => (
              <span key={one.result.name} className="kline-of">{wordsOf(one)}{one.result.lines.filter((line) => line.name).map((line) => entry(one, line))}</span>
            ))}
          </>
        )) : null}
        {bar && volume ? title(layout.panes[0], row, t("{0} 的成交量", dates[day]), <span>{t("成交量（股）")} <b>{figure(bar.volume ?? null)}</b></span>) : null}
        {bar ? shown.map((one, index) => (
          <div key={one.result.name}>
            {title(layout.panes[index + (volume ? 1 : 0)], row, t("{0} 的 {1} 数值", dates[day], glossed(one.result.name)), (
              <>
                <span><b>{glossed(one.result.name)}</b></span>
                {wordsOf(one)}
                {one.result.lines.filter((line) => line.name).map((line) => entry(one, line))}
              </>
            ))}
          </div>
        )) : null}
      </div>
      <div className="sr-only" aria-live="polite">{said}</div>
      <p className="formula-hint">
        {t("滚轮只缩放，左键拖拽只平移。键盘：←→ 逐根移动十字线，Shift+←→ 平移，+− 缩放，End 最新，Home 全部。")}
        {formulas.length ? <>{gap}{t("箭头朝上是买，朝下是卖，菱形是状态。窗口超过 {0} 根时不写字，只画箭头；下面的列表写全。", DENSE)}</> : null}
        {drawnOnPrice.length ? <>{gap}{t("主图指标打开时不画页面自带的均线。")}</> : null}
      </p>
    </div>
  );
}
