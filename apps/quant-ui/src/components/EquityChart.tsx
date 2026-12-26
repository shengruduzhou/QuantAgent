import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import type { EquityPoint } from "../api/types";
import { useTimeWindow } from "../hooks/useTimeWindow";
import { useVNextChartPalette } from "../vnext/theme";
import { EChart } from "./EChart";
import { tooltipLines } from "./tooltip";
import { locale, t } from "../i18n";
import { formatPercent, signed } from "../utils/format";

interface EquityChartProps {
  points: EquityPoint[];
  /** What `benchmarkNav` is; the page knows, the file does not say. */
  against?: string;
  /** A withdrawn series is drawn without the colour of a usable result. */
  withdrawn?: boolean;
}

const compact = new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 2 });

/** Drawdown is stored as a negative fraction (-0.0609); read it as a percent. */
export function formatDrawdownAxis(value: number): string {
  return Number.isFinite(value) ? formatPercent(value, Math.abs(value) < 0.1 && value !== 0 ? 1 : 0) : "";
}

const known = (value: number | null | undefined, format: (value: number) => string): string => (typeof value === "number" && Number.isFinite(value) ? format(value) : t("未测量"));
const yuan = (value: number): string => t("{0} 元", value.toLocaleString(locale, { maximumFractionDigits: 0 }));
const percent = (value: number): string => `${signed(value * 100)}%`;

/** Net value, the lead over the comparison and the drawdown, one above the other on one time axis. */
export function EquityChart({ points, against = t("参考基准"), withdrawn = false }: EquityChartProps): JSX.Element {
  const palette = useVNextChartPalette();
  const dates = useMemo(() => points.map((point) => point.datetime.slice(0, 10)), [points]);
  const { time } = useTimeWindow(dates);
  const option = useMemo<EChartsOption>(() => {
    // The comparison is an index (~1.0) or another sum of money: plotted raw it sat flat
    // at 0 and hid a benchmark that beat the strategy. Start it at the portfolio's first NAV.
    const anchor = points.find((point) => point.benchmarkNav && Number.isFinite(point.benchmarkNav) && Number.isFinite(point.nav));
    const scale = anchor ? anchor.nav / (anchor.benchmarkNav as number) : null;
    const compared = points.map((point) => (scale !== null && point.benchmarkNav ? point.benchmarkNav * scale : null));
    const lead = points.map((point, index) => (compared[index] ? point.nav / compared[index] - 1 : null));
    const line = withdrawn ? palette.muted : palette.primary;
    const loss = withdrawn ? palette.muted : palette.danger; // a risk measure: status red, not the market red that means "up"
    const drawn = { type: "line" as const, showSymbol: false };
    // From top to bottom: one pane per question, each with its own unit; two panes when nothing is compared.
    const panes = [
      { name: t("净值（元）"), height: scale === null ? 58 : 44, format: (value: number) => compact.format(value), series: [
        { ...drawn, name: t("组合"), data: points.map((point) => point.nav), lineStyle: { color: line, width: 2 }, itemStyle: { color: line } },
        ...(scale === null ? [] : [{ ...drawn, name: against, data: compared, lineStyle: { color: palette.muted, width: 1.5, type: "dashed" as const }, itemStyle: { color: palette.muted } }]),
      ] },
      ...(scale === null ? [] : [{ name: t("组合累计多出"), height: 14, format: formatDrawdownAxis, series: [
        { ...drawn, name: t("组合累计多出"), data: lead, lineStyle: { color: line, width: 1.5 }, itemStyle: { color: line } }] }]),
      { name: t("回撤"), height: scale === null ? 18 : 13, format: formatDrawdownAxis, series: [
        { ...drawn, name: t("回撤"), data: points.map((point) => point.drawdown), lineStyle: { color: loss, width: 1.5 }, itemStyle: { color: loss }, areaStyle: { color: loss, opacity: 0.12 } }] },
    ];
    const gap = 6; // per cent of the height, for the name of a pane; the dates and the slider take the last 9
    const tops = panes.map((_, index) => 8 + panes.slice(0, index).reduce((sum, pane) => sum + pane.height + gap, 0));
    return {
      animation: false,
      legend: { show: scale !== null, right: 0, left: "auto", data: [t("组合"), against] },
      tooltip: {
        trigger: "axis",
        // The lines of three panes share one date; the default prints it once per pane.
        formatter: (params: unknown) => {
          const index = (params as Array<{ dataIndex: number }>)[0]?.dataIndex;
          const point = points[index];
          return !point ? "" : tooltipLines(dates[index], [
            t("组合：{0}", known(point.nav, yuan)),
            ...(scale === null ? [] : [t("{0}：{1}", against, known(compared[index], yuan)), t("组合累计多出：{0}", known(lead[index], percent))]),
            t("回撤：{0}", known(point.drawdown, percent)),
          ]);
        },
      },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: panes.map((pane, index) => ({ left: 56, right: 12, top: `${tops[index]}%`, height: `${pane.height}%` })),
      xAxis: panes.map((_, index) => ({ type: "category", gridIndex: index, boundaryGap: false, data: dates, axisTick: { show: false }, axisLabel: { show: index === panes.length - 1 } })),
      yAxis: panes.map((pane, index) => ({
        type: "value", gridIndex: index, scale: true, splitNumber: index ? 2 : 5, max: pane.name === t("回撤") ? 0 : undefined, axisTick: { show: false }, axisLine: { show: false },
        name: pane.name, nameGap: 10, nameTextStyle: { align: "left", padding: [0, 0, 0, -48] }, axisLabel: { hideOverlap: true, formatter: pane.format },
      })),
      series: panes.flatMap((pane, index) => pane.series.map((series) => ({ ...series, xAxisIndex: index, yAxisIndex: index }))),
    };
  }, [against, dates, palette, points, withdrawn]);

  const compared = points.some((point) => point.benchmarkNav !== null);
  return <EChart option={option} time={time} className="equity-chart" ariaLabel={compared ? t("组合与{0}的净值、累计差距和回撤{1}", against, withdrawn ? t("（作废）") : "") : t("组合净值、回撤{0}", withdrawn ? t("（作废）") : "")} />;
}
