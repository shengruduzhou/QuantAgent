import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import type { KlineBar } from "../../api/types";
import { EChart } from "../../components/EChart";
import { tooltipLines } from "../../components/tooltip";
import { useTimeWindow } from "../../hooks/useTimeWindow";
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

function formatNumber(value: number | null | undefined, digits = 2): string {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

export function MarketCandlestickChart({ bars, symbol }: { bars: KlineBar[]; symbol: string }): JSX.Element {
  const palette = useVNextChartPalette();
  const dates = useMemo(() => bars.map((bar) => bar.datetime.slice(0, 10)), [bars]);
  const { time, moved, latest, showLatest } = useTimeWindow(dates, { series: symbol, latest: YEAR });

  const option = useMemo<EChartsOption>(() => {
    const ma20 = movingAverage(bars, 20);
    const ma60 = movingAverage(bars, 60);
    const ma120 = movingAverage(bars, 120);
    return {
      animation: false,
      legend: { left: 8, data: ["MA20", "MA60", "MA120"] },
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
            t("成交量 {0}", typeof bar.volume === "number" ? bar.volume.toLocaleString(locale) : "—"),
            t("成交额 {0}", typeof bar.amount === "number" ? bar.amount.toLocaleString(locale, { notation: "compact", maximumFractionDigits: 2 }) : "—"),
          ]);
        },
      },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: [
        { left: 40, right: 60, top: 34, height: "61%" },
        { left: 40, right: 60, top: "72%", height: "18%" },
      ],
      xAxis: [
        { type: "category", data: dates, boundaryGap: false, axisLine: { onZero: false }, splitLine: { show: false }, min: "dataMin", max: "dataMax" },
        { type: "category", gridIndex: 1, data: dates, boundaryGap: false, axisLine: { onZero: false }, axisLabel: { show: false }, splitLine: { show: false }, min: "dataMin", max: "dataMax" },
      ],
      yAxis: [
        { scale: true, splitArea: { show: false }, position: "right" },
        { min: 0, gridIndex: 1, splitNumber: 2, position: "right", axisLabel: { showMaxLabel: false, formatter: (value: number) => new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 1 }).format(value) } },
      ],
      series: [
        {
          name: t("K线"),
          type: "candlestick",
          data: bars.map((bar) => [bar.open, bar.close, bar.low, bar.high]),
          itemStyle: { color: palette.positive, color0: palette.negative, borderColor: palette.positive, borderColor0: palette.negative },
        },
        // Slot 2 is green, which in this chart means "down", so the averages skip it.
        { name: "MA20", type: "line", data: ma20, showSymbol: false, color: palette.series[0], lineStyle: { width: 1.2 } },
        { name: "MA60", type: "line", data: ma60, showSymbol: false, color: palette.series[2], lineStyle: { width: 1.2 } },
        { name: "MA120", type: "line", data: ma120, showSymbol: false, color: palette.series[3], lineStyle: { width: 1.4 } },
        {
          name: t("成交量"),
          type: "bar",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: bars.map((bar) => ({ value: bar.volume ?? null, itemStyle: { color: bar.close >= bar.open ? palette.positive : palette.negative, opacity: 0.72 } })),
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
