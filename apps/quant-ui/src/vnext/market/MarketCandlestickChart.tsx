import { useCallback, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import type { KlineBar } from "../../api/types";
import { EChart } from "../../components/EChart";
import { tooltipLines } from "../../components/tooltip";
import { useTimeWindow } from "../../hooks/useTimeWindow";
import { formatAmount, formatCompact, formatNumber, signed } from "../../utils/format";
import { useVNextChartPalette } from "../theme";
import { formulaSeries, onBars, placed } from "./formulaSeries";
import { formulaColor, glossed, type FormulaResult } from "./formulas";
import { locale, t } from "../../i18n";

/** Preset ranges, in trading sessions counted back from the latest bar. */
const YEAR = 250;
const RANGES: Array<[string, number]> = [[t("60 日"), 60], [t("120 日"), 120], [t("1 年"), YEAR], [t("全部"), Number.POSITIVE_INFINITY]];
/** With more days than this in the window the words of the marks would cover each other and the candles. */
const DENSE = 260;
/** Heights in pixels once formulas have panels of their own below the volume. */
const PIXELS = { top: 24, main: 340, dates: 36, volume: 80, between: 34, panel: 130, slider: 34 };
const NONE: FormulaResult[] = [];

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
/** Whether a bar's volume was restated for later share changes. */
const restated = (bar: KlineBar): boolean => { const { scale } = bar as KlineBar & { scale?: number | null }; return !!scale && Math.abs(scale - 1) > 1e-9; };

export function MarketCandlestickChart({ bars, symbol, formulas = NONE }: { bars: KlineBar[]; symbol: string; formulas?: FormulaResult[] }): JSX.Element {
  const palette = useVNextChartPalette();
  const dates = useMemo(() => bars.map((bar) => bar.datetime.slice(0, 10)), [bars]);
  const { time, moved, latest, showLatest } = useTimeWindow(dates, { series: symbol, latest: YEAR });
  const [pointed, setPointed] = useState<number | null>(null);
  const point = useCallback((index: number | null) => setPointed(index), []);

  // A formula on the price lies over the candles; every other one has a panel of its own under the volume.
  const found = useMemo(() => formulas.map((result) => placed(result, dates)), [formulas, dates]);
  const panels = found.filter(({ result }) => !result.onPrice);
  const overlaid = found.length > panels.length;
  const dense = time.end - time.start >= DENSE;
  const height = panels.length
    ? PIXELS.top + PIXELS.main + PIXELS.dates + PIXELS.volume + panels.length * (PIXELS.between + PIXELS.panel) + PIXELS.slider
    : undefined;

  const option = useMemo<EChartsOption>(() => {
    const onPrice = found.filter(({ result }) => result.onPrice);
    const below = found.filter(({ result }) => !result.onPrice);
    // The kind of line tells the averages apart, the colour only helps. None is green or red: those are the candles.
    // A formula on the price draws its own averages.
    const averages = onPrice.length ? [] : ([[20, "solid", palette.series[0]], [60, "dashed", palette.series[1]], [120, "dotted", palette.text]] as const)
      .map(([days, type, color]) => ({ name: `MA${days}`, type, color, values: movingAverage(bars, days) }));
    const marked = new Map<number, string[]>();
    for (const { result, at } of found) {
      for (const mark of result.marks) {
        const day = at[mark.index];
        const said = marked.get(day) ?? [];
        if (!said.includes(mark.ownerWord)) marked.set(day, [...said, mark.ownerWord]);
      }
    }
    const grids = below.length ? [
      { left: 64, right: 56, top: PIXELS.top, height: PIXELS.main },
      { left: 64, right: 56, top: PIXELS.top + PIXELS.main + PIXELS.dates, height: PIXELS.volume },
      ...below.map((_, index) => ({
        left: 64, right: 56, height: PIXELS.panel,
        top: PIXELS.top + PIXELS.main + PIXELS.dates + PIXELS.volume + PIXELS.between + index * (PIXELS.panel + PIXELS.between),
      })),
    ] : [
      { left: 64, right: 56, top: 12, height: "65%" },
      { left: 64, right: 56, top: "74%", height: "16%" },
    ];
    return {
      animation: false,
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "cross" },
        // At the top of the chart and beside the pointer: with panels below it would leave the screen.
        ...(below.length ? { confine: true } : {}),
        formatter: (params: unknown) => {
          const list = Array.isArray(params) ? params as Array<Record<string, unknown>> : [];
          const first = list[0];
          const named = typeof first?.axisValue === "string" ? dates.indexOf(first.axisValue) : -1;
          const dataIndex = named >= 0 ? named : typeof first?.dataIndex === "number" ? first.dataIndex : -1;
          const bar = bars[dataIndex];
          if (!bar) return "";
          const previous = dataIndex > 0 ? bars[dataIndex - 1].close : null;
          const change = previous && previous !== 0 ? bar.close / previous - 1 : null;
          const said = marked.get(dataIndex);
          return tooltipLines(bar.datetime.slice(0, 10), [
            t("开 {0}　高 {1}", formatNumber(bar.open), formatNumber(bar.high)),
            t("低 {0}　收 {1}", formatNumber(bar.low), formatNumber(bar.close)),
            t("涨跌 {0}", change === null ? "—" : `${signed(change * 100)}%`),
            restated(bar) ? t("成交量 {0} 股（复权后）", formatNumber(bar.volume, 0)) : t("成交量 {0} 股", formatNumber(bar.volume, 0)),
            t("成交额 {0}元", formatAmount(bar.amount)),
            ...(said ? [t("标记：{0}", said.map(glossed).join(" · "))] : []),
            ...(averages.length ? [averages.map(({ name, values }) => `${name} ${values[dataIndex] === null ? "—" : formatNumber(values[dataIndex])}`).join("  ")] : []),
          ]);
        },
      },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: grids,
      // The date stands in the tooltip; at the crosshair it would stand there twice more.
      xAxis: grids.map((_, index) => ({
        type: "category" as const, data: dates, splitLine: { show: false }, axisPointer: { label: { show: false } },
        ...(index ? { gridIndex: index, axisLabel: { show: false } } : {}),
      })),
      yAxis: [
        { scale: true, splitArea: { show: false } },
        { min: 0, gridIndex: 1, splitNumber: 2, axisLabel: { showMaxLabel: false, formatter: compact } },
        ...below.map(({ result }, index) => ({
          gridIndex: index + 2, splitNumber: 3, name: glossed(result.name), nameGap: 8, nameTextStyle: { align: "left" as const, padding: [0, 0, 0, -56] },
          axisLabel: { formatter: compact },
        })),
      ],
      series: [
        {
          name: t("K线"),
          type: "candlestick",
          data: bars.map((bar) => [bar.open, bar.close, bar.low, bar.high]),
          // Hollow when it rose, filled when it fell: usual in China, and readable without the colours.
          itemStyle: { color: palette.surface, color0: palette.negative, borderColor: palette.positive, borderColor0: palette.negative },
        },
        ...averages.map(({ name, type, color, values }) => ({
          name, type: "line" as const, data: values, showSymbol: false, color, lineStyle: { width: 1.6, type },
          // A line height of its own: ECharts would measure one before the Chinese font is there, and print the names over each other.
          endLabel: { show: true, formatter: "{a}", color: palette.text, distance: 4, lineHeight: 16 }, labelLayout: { moveOverlap: "shiftY" as const },
        })),
        {
          name: t("成交量"),
          type: "bar",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: bars.map((bar) => ({ value: bar.volume ?? null, itemStyle: bar.close >= bar.open ? { color: palette.surface, borderColor: palette.positive } : { color: palette.negative } })),
        },
        ...onPrice.flatMap((one) => formulaSeries(one, bars, palette, 0, !dense, glossed)),
        ...below.flatMap((one, index) => formulaSeries(one, bars, palette, index + 2, !dense, glossed)),
      ],
    } as EChartsOption;
  }, [bars, dates, palette, found, dense]);

  const day = pointed !== null && bars[pointed] ? pointed : time.end;
  return (
    <>
      <div className="kline-range" role="group" aria-label={t("K 线区间")}>
        {RANGES.map(([label, sessions]) => (
          <button key={sessions} type="button" className="atlas-action" aria-pressed={!moved && latest === sessions} onClick={() => showLatest(sessions)}>{label}</button>
        ))}
        {moved ? <span aria-live="polite">{t("{0} 至 {1}，{2} 根", dates[time.start], dates[time.end], time.end - time.start + 1)}</span> : null}
        <small>{t("滚轮只缩放，左键拖拽只平移。键盘：←→ 平移，+− 缩放，End 最新，Home 全部。")}</small>
      </div>
      {formulas.length && bars[day] ? (
        <dl className="formula-readout" aria-label={t("{0} 的指标数值", dates[day])}>
          {found.map((one) => {
            const at = one.at.indexOf(day);
            const words = [...new Set(one.result.marks.filter((mark) => mark.index === at).map((mark) => mark.ownerWord))];
            return (
              <div key={one.result.name}>
                <dt>{glossed(one.result.name)} <small>{dates[day]}</small></dt>
                <dd>
                  {words.length ? <strong>{words.map(glossed).join(" · ")}</strong> : null}
                  {one.result.lines.filter((line) => line.name).map((line) => (
                    <span key={line.name}>
                      {line.drawn ? <i aria-hidden="true" data-kind={line.styles.includes("POINTDOT") ? "dotted" : undefined} style={{ color: formulaColor(line.color, palette, palette.formula.blue) }} /> : null}
                      {glossed(line.name ?? "")} <b>{figure(onBars(line.values, one, bars.length)[day])}</b>
                    </span>
                  ))}
                </dd>
              </div>
            );
          })}
        </dl>
      ) : null}
      <EChart
        option={option}
        className="kline-chart"
        style={height ? { height } : undefined}
        ariaLabel={formulas.length
          ? t("{0} K 线、成交量与指标 {1}", symbol, formulas.map(({ name }) => name).join(t("、")))
          : t("{0} K 线、成交量与 MA20、MA60、MA120", symbol)}
        time={time}
        onPointer={formulas.length ? point : undefined}
      />
      {formulas.length && (dense || overlaid) ? (
        <p className="formula-hint">
          {dense ? t("窗口超过 {0} 根时标记只画菱形，放大后显示文字；下面的列表写全。", DENSE) : null}
          {overlaid ? t("主图指标打开时不画页面自带的均线。") : null}
        </p>
      ) : null}
    </>
  );
}
