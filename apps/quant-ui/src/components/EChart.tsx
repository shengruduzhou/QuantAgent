import { useEffect, useMemo, useRef, type CSSProperties, type KeyboardEvent } from "react";
import type { EChartsOption } from "echarts";
import { BarChart, CandlestickChart, LineChart, ScatterChart } from "echarts/charts";
import { DataZoomComponent, GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import { init, use, type EChartsCoreOption, type EChartsType } from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useVNextChartPalette, type VNextChartPalette } from "../vnext/theme";

use([BarChart, CandlestickChart, LineChart, ScatterChart, DataZoomComponent, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer]);

interface EChartProps {
  option: EChartsOption;
  className?: string;
  ariaLabel?: string;
  interactive?: boolean;
  onClick?: (params: unknown) => void;
  onDataZoom?: (params: unknown, chart: EChartsType) => void;
  onKeyDown?: (event: KeyboardEvent<HTMLDivElement>) => void;
  style?: CSSProperties;
}

export function EChart({
  option,
  className,
  ariaLabel,
  interactive = false,
  onClick,
  onDataZoom,
  onKeyDown,
  style,
}: EChartProps): JSX.Element {
  const palette = useVNextChartPalette();
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<EChartsType | null>(null);

  useEffect(() => {
    if (!containerRef.current) return undefined;
    const chart = init(containerRef.current, undefined, { renderer: "canvas" });
    chartRef.current = chart;
    const observer = new ResizeObserver(() => chart.resize());
    observer.observe(containerRef.current);
    return () => {
      observer.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  const themedOption = useMemo(() => applyWorkstationTheme(option, palette), [option, palette]);

  useEffect(() => {
    chartRef.current?.setOption({
      textStyle: {
        fontFamily: '"Inter Variable", "Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", sans-serif',
        color: palette.text,
      },
      ...themedOption,
    } as EChartsCoreOption, { notMerge: true });
  }, [palette.text, themedOption]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !onClick) return undefined;
    chart.on("click", onClick);
    return () => {
      chart.off("click", onClick);
    };
  }, [onClick]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !onDataZoom) return undefined;
    const handler = (params: unknown): void => onDataZoom(params, chart);
    chart.on("datazoom", handler);
    return () => {
      chart.off("datazoom", handler);
    };
  }, [onDataZoom]);

  return (
    <div
      ref={containerRef}
      className={className ?? "chart"}
      role={interactive ? "application" : "img"}
      tabIndex={interactive ? 0 : undefined}
      aria-label={ariaLabel ?? "QuantAgent 数据图表"}
      onKeyDown={onKeyDown}
      style={style}
    />
  );
}

type Options = Record<string, unknown>;

const part = (value: unknown, key: string): Options => {
  const child = (value as Options | undefined)?.[key];
  return child && typeof child === "object" ? child as Options : {};
};

/** Every chart wears the active theme; a page only chooses its series colours. */
function applyWorkstationTheme(option: EChartsOption, palette: VNextChartPalette): EChartsOption {
  const line = (value: unknown, key: string, color: string): Options => ({ ...part(value, key), lineStyle: { ...part(part(value, key), "lineStyle"), color } });
  const area = (color: string): Options => ({ lineStyle: { color }, areaStyle: { color } });
  const themeAxis = (axis: unknown): unknown => {
    if (Array.isArray(axis)) return axis.map(themeAxis);
    return axis && {
      ...axis,
      axisLabel: { ...part(axis, "axisLabel"), color: palette.text },
      nameTextStyle: { ...part(axis, "nameTextStyle"), color: palette.muted },
      axisLine: line(axis, "axisLine", palette.axis),
      splitLine: line(axis, "splitLine", palette.grid),
    };
  };
  return {
    ...option,
    backgroundColor: "transparent",
    tooltip: { ...part(option, "tooltip"), backgroundColor: palette.tooltip, borderColor: palette.tooltipBorder, textStyle: { ...part(part(option, "tooltip"), "textStyle"), color: palette.tooltipText } },
    legend: { ...part(option, "legend"), textStyle: { ...part(part(option, "legend"), "textStyle"), color: palette.text } },
    xAxis: themeAxis(option.xAxis),
    yAxis: themeAxis(option.yAxis),
    dataZoom: Array.isArray(option.dataZoom) ? option.dataZoom.map((zoom) => ({
      ...zoom, borderColor: palette.axis, backgroundColor: palette.slider, textStyle: { color: palette.text },
      dataBackground: area(palette.sliderData), selectedDataBackground: area(palette.sliderSelected),
    })) : option.dataZoom,
  } as EChartsOption;
}
