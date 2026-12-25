import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import type { KlineBar } from "../../api/types";
import { EChart } from "../../components/EChart";
import { tooltipLines } from "../../components/tooltip";
import { useTimeWindow } from "../../hooks/useTimeWindow";
import { formatAmount, formatNumber } from "../../utils/format";
import { useVNextChartPalette } from "../theme";
import { locale, t } from "../../i18n";

/** Preset ranges, in trading sessions counted back from the latest bar. */
const YEAR = 250;
const RANGES: Array<[string, number]> = [[t("60 日"), 60], [t("120 日"), 120], [t("1 年"), YEAR], [t("全部"), Number.POSITIVE_INFINITY]];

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

export function MarketCandlestickChart({ bars, symbol }: { bars: KlineBar[]; symbol: string }): JSX.Element {
  const palette = useVNextChartPalette();
  const dates = useMemo(() => bars.map((bar) => bar.datetime.slice(0, 10)), [bars]);
  const { time, moved, latest, showLatest } = useTimeWindow(dates, { series: symbol, latest: YEAR });

  const option = useMemo<EChartsOption>(() => {
    // The kind of line tells the averages apart, the colour only helps. None is green or red: those are the candles.
    const averages = ([[20, "solid", palette.series[0]], [60, "dashed", palette.series[1]], [120, "dotted", palette.text]] as const)
      .map(([days, type, color]) => ({ name: `MA${days}`, type, color, values: movingAverage(bars, days) }));
    return {
      animation: false,
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "cross" },
        formatter: (params: unknown) => {
          const list = Array.isArray(params) ? params as Array<Record<string, unknown>> : [];
          const first = list[0];
          const dataIndex = typeof first?.dataIndex === "number" ? first.dataIndex : -1;
          const bar = bars[dataIndex];
          if (!bar) return "";
          const previous = dataIndex > 0 ? bars[dataIndex - 1].close : null;
          const change = previous && previous !== 0 ? bar.close / previous - 1 : null;
          return tooltipLines(bar.datetime.slice(0, 10), [
            t("开 {0}　高 {1}", formatNumber(bar.open), formatNumber(bar.high)),
            t("低 {0}　收 {1}", formatNumber(bar.low), formatNumber(bar.close)),
            t("涨跌 {0}", change === null ? "—" : `${change >= 0 ? "+" : ""}${(change * 100).toFixed(2)}%`),
            t("成交量 {0}", formatNumber(bar.volume, 0)),
            t("成交额 {0}", formatAmount(bar.amount)),
            averages.map(({ name, values }) => `${name} ${values[dataIndex] === null ? "—" : formatNumber(values[dataIndex])}`).join("  "),
          ]);
        },
      },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: [
        { left: 64, right: 56, top: 12, height: "65%" },
        { left: 64, right: 56, top: "74%", height: "16%" },
      ],
      // The date stands in the tooltip; at the crosshair it would stand there twice more.
      xAxis: [
        { type: "category", data: dates, splitLine: { show: false }, axisPointer: { label: { show: false } } },
        { type: "category", gridIndex: 1, data: dates, axisLabel: { show: false }, splitLine: { show: false }, axisPointer: { label: { show: false } } },
      ],
      yAxis: [
        { scale: true, splitArea: { show: false } },
        { min: 0, gridIndex: 1, splitNumber: 2, axisLabel: { showMaxLabel: false, formatter: (value: number) => new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 1 }).format(value) } },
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
      ],
    };
  }, [bars, dates, palette]);

  return (
    <>
      <div className="kline-range" role="group" aria-label={t("K 线区间")}>
        {RANGES.map(([label, sessions]) => (
          <button key={sessions} type="button" className="atlas-action" aria-pressed={!moved && latest === sessions} onClick={() => showLatest(sessions)}>{label}</button>
        ))}
        {moved ? <span aria-live="polite">{t("{0} 至 {1}，{2} 根", dates[time.start], dates[time.end], time.end - time.start + 1)}</span> : null}
        <small>{t("滚轮只缩放，左键拖拽只平移。键盘：←→ 平移，+− 缩放，End 最新，Home 全部。")}</small>
      </div>
      <EChart option={option} className="kline-chart" ariaLabel={t("{0} K 线、成交量与 MA20、MA60、MA120", symbol)} time={time} />
    </>
  );
}
