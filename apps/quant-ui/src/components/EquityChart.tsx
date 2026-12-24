import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import type { EquityPoint } from "../api/types";
import { useTimeWindow } from "../hooks/useTimeWindow";
import { useVNextChartPalette } from "../vnext/theme";
import { EChart } from "./EChart";
import { locale, t } from "../i18n";

interface EquityChartProps {
  points: EquityPoint[];
  /** A withdrawn series is drawn without the colour of a usable result. */
  withdrawn?: boolean;
}

const compact = new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 2 });

/** Drawdown is stored as a negative fraction (-0.0609); read it as a percent. */
export function formatDrawdownAxis(value: number): string {
  if (!Number.isFinite(value)) return "";
  return `${(value * 100).toFixed(Math.abs(value) < 0.1 && value !== 0 ? 1 : 0)}%`;
}

const measured = (format: (value: number) => string) => (value: unknown): string => {
  const number = Array.isArray(value) ? value.at(-1) : value;
  return typeof number === "number" && Number.isFinite(number) ? format(number) : t("未测量");
};
const nav = measured((value) => value.toLocaleString(locale, { maximumFractionDigits: 2 }));
const percent = measured((value) => `${(value * 100).toFixed(2)}%`);

export function EquityChart({ points, withdrawn = false }: EquityChartProps): JSX.Element {
  const palette = useVNextChartPalette();
  const dates = useMemo(() => points.map((point) => point.datetime.slice(0, 10)), [points]);
  const { time } = useTimeWindow(dates);
  const option = useMemo<EChartsOption>(() => {
    // Benchmark NAV arrives as an index (~1.0) while the portfolio NAV is CNY:
    // plotted raw it sat flat at 0 on the CNY axis and hid a benchmark that
    // beat the strategy (round-29 R6). Rebase it to the portfolio's first NAV.
    const anchor = points.find((point) => point.benchmarkNav && Number.isFinite(point.benchmarkNav) && Number.isFinite(point.nav));
    const scale = anchor ? anchor.nav / (anchor.benchmarkNav as number) : null;
    const line = withdrawn ? palette.muted : palette.primary;
    const category = { type: "category" as const, boundaryGap: false, data: dates, axisTick: { show: false } };
    const paneName = { align: "left" as const, color: palette.muted, fontSize: 11 };
    const value = { type: "value" as const, scale: true, axisTick: { show: false }, axisLine: { show: false } };
    return {
      animation: false,
      legend: { show: scale !== null, left: 56, data: [t("组合"), t("基准")] },
      tooltip: { trigger: "axis", textStyle: { fontSize: 12 } },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      // The lower panes get two ticks each so that their labels never overlap.
      grid: [
        { left: 60, right: 40, top: 28, height: scale === null ? "54%" : "39%" }, { left: 60, right: 40, top: "72%", height: "17%" },
        ...(scale === null ? [] : [{ left: 60, right: 40, top: "51%", height: "14%" }]),
      ],
      xAxis: [
        { ...category, axisLabel: { show: false } },
        { ...category, gridIndex: 1, axisLabel: { fontSize: 11 } },
        ...(scale === null ? [] : [{ ...category, gridIndex: 2, axisLabel: { show: false } }]),
      ],
      yAxis: [
        { ...value, axisLabel: { fontSize: 11, formatter: (amount: number) => compact.format(amount) } },
        { ...value, gridIndex: 1, max: 0, splitNumber: 2, name: t("回撤"), nameTextStyle: paneName, nameGap: 6, axisLabel: { fontSize: 11, hideOverlap: true, formatter: formatDrawdownAxis } },
        ...(scale === null ? [] : [{ ...value, gridIndex: 2, splitNumber: 2, name: t("比基准累计多"), nameTextStyle: paneName, nameGap: 6, axisLabel: { fontSize: 11, hideOverlap: true, formatter: formatDrawdownAxis } }]),
      ],
      series: [
        {
          name: t("组合"),
          type: "line",
          data: points.map((point) => point.nav),
          showSymbol: false,
          lineStyle: { color: line, width: 2 },
          itemStyle: { color: line },
          tooltip: { valueFormatter: nav },
        },
        ...(scale === null ? [] : [{
          name: t("基准"),
          type: "line" as const,
          data: points.map((point) => (point.benchmarkNav === null ? null : point.benchmarkNav * scale)),
          showSymbol: false,
          lineStyle: { color: palette.muted, width: 1.5, type: "dashed" as const },
          itemStyle: { color: palette.muted },
          tooltip: { valueFormatter: nav },
        }]),
        {
          name: t("回撤"),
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
        ...(scale === null ? [] : [{
          name: t("比基准累计多"),
          type: "line" as const,
          xAxisIndex: 2,
          yAxisIndex: 2,
          data: points.map((point) => (point.benchmarkNav ? point.nav / (point.benchmarkNav * scale) - 1 : null)),
          showSymbol: false,
          lineStyle: { color: line, width: 1.5 },
          itemStyle: { color: line },
          markLine: { silent: true, symbol: "none", label: { show: false }, lineStyle: { color: palette.muted, type: "solid" as const, width: 1 }, data: [{ yAxis: 0 }] },
          tooltip: { valueFormatter: percent },
        }]),
      ],
    };
  }, [dates, palette, points, withdrawn]);

  return <EChart option={option} time={time} style={{ height: 480 }} ariaLabel={t("组合{0}净值、回撤{1}", points.some((point) => point.benchmarkNav !== null) ? t("与基准") : "", withdrawn ? t("（作废）") : "")} />;
}
