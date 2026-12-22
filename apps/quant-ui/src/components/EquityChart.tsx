import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import type { EquityPoint } from "../api/types";
import { useVNextChartPalette } from "../vnext/theme";
import { EChart } from "./EChart";

interface EquityChartProps {
  points: EquityPoint[];
  /** A withdrawn series is drawn without the colour of a usable result. */
  withdrawn?: boolean;
}

const compact = new Intl.NumberFormat("zh-CN", { notation: "compact", maximumFractionDigits: 2 });

/** Drawdown is stored as a negative fraction (-0.0609); read it as a percent. */
export function formatDrawdownAxis(value: number): string {
  if (!Number.isFinite(value)) return "";
  return `${(value * 100).toFixed(Math.abs(value) < 0.1 && value !== 0 ? 1 : 0)}%`;
}

const measured = (format: (value: number) => string) => (value: unknown): string => {
  const number = Array.isArray(value) ? value.at(-1) : value;
  return typeof number === "number" && Number.isFinite(number) ? format(number) : "未测量";
};
const nav = measured((value) => value.toLocaleString("zh-CN", { maximumFractionDigits: 2 }));
const percent = measured((value) => `${(value * 100).toFixed(2)}%`);

export function EquityChart({ points, withdrawn = false }: EquityChartProps): JSX.Element {
  const palette = useVNextChartPalette();
  const option = useMemo<EChartsOption>(() => {
    // Benchmark NAV arrives as an index (~1.0) while the portfolio NAV is CNY:
    // plotted raw it sat flat at 0 on the CNY axis and hid a benchmark that
    // beat the strategy (round-29 R6). Rebase it to the portfolio's first NAV.
    const anchor = points.find((point) => point.benchmarkNav && Number.isFinite(point.benchmarkNav) && Number.isFinite(point.nav));
    const scale = anchor ? anchor.nav / (anchor.benchmarkNav as number) : null;
    const line = withdrawn ? palette.muted : palette.primary;
    const dates = points.map((point) => point.datetime.slice(0, 10));
    const category = { type: "category" as const, boundaryGap: false, data: dates, axisTick: { show: false } };
    const value = { type: "value" as const, scale: true, axisTick: { show: false }, axisLine: { show: false } };
    return {
      animation: false,
      legend: { show: scale !== null, top: 0, left: 56, data: ["组合", "基准"], itemWidth: 16, itemHeight: 2, textStyle: { fontSize: 12 } },
      tooltip: { trigger: "axis", textStyle: { fontSize: 12 } },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      // The drawdown pane gets two ticks and ~22% so its labels never overlap.
      grid: [{ left: 60, right: 16, top: 28, height: "50%" }, { left: 60, right: 16, top: "66%", height: "20%" }],
      xAxis: [
        { ...category, axisLabel: { show: false } },
        { ...category, gridIndex: 1, axisLabel: { fontSize: 11, hideOverlap: true } },
      ],
      yAxis: [
        { ...value, axisLabel: { fontSize: 11, formatter: (amount: number) => compact.format(amount) } },
        { ...value, gridIndex: 1, max: 0, splitNumber: 2, axisLabel: { fontSize: 11, hideOverlap: true, formatter: formatDrawdownAxis } },
      ],
      dataZoom: [
        { type: "inside", xAxisIndex: [0, 1], filterMode: "none", zoomOnMouseWheel: true, moveOnMouseMove: true, moveOnMouseWheel: false },
        { type: "slider", xAxisIndex: [0, 1], bottom: 2, height: 16, showDetail: false },
      ],
      series: [
        {
          name: "组合",
          type: "line",
          data: points.map((point) => point.nav),
          showSymbol: false,
          lineStyle: { color: line, width: 2 },
          itemStyle: { color: line },
          tooltip: { valueFormatter: nav },
        },
        ...(scale === null ? [] : [{
          name: "基准",
          type: "line" as const,
          data: points.map((point) => (point.benchmarkNav === null ? null : point.benchmarkNav * scale)),
          showSymbol: false,
          lineStyle: { color: palette.muted, width: 1.5, type: "dashed" as const },
          itemStyle: { color: palette.muted },
          tooltip: { valueFormatter: nav },
        }]),
        {
          name: "回撤",
          type: "line",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: points.map((point) => point.drawdown),
          showSymbol: false,
          // A risk measure, so status danger, not market red, which means "up".
          lineStyle: { color: withdrawn ? palette.muted : palette.danger, width: 1.5 },
          itemStyle: { color: withdrawn ? palette.muted : palette.danger },
          areaStyle: { color: withdrawn ? palette.muted : palette.danger, opacity: 0.16 },
          tooltip: { valueFormatter: percent },
        },
      ],
    };
  }, [palette, points, withdrawn]);

  return <EChart option={option} className="chart" style={{ height: 320 }} ariaLabel={`组合${points.some((point) => point.benchmarkNav !== null) ? "与基准" : ""}净值、回撤${withdrawn ? "（作废）" : ""}；滚轮缩放，拖动平移`} />;
}
