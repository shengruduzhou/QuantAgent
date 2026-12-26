import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type MutableRefObject } from "react";
import type { EChartsOption } from "echarts";
import { BarChart, CandlestickChart, CustomChart, LineChart, ScatterChart } from "echarts/charts";
import { DataZoomComponent, GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import { LabelLayout } from "echarts/features";
import { init, use, type EChartsCoreOption, type EChartsType } from "echarts/core";
import { CanvasRenderer } from "echarts/renderers";
import { useVNextChartPalette, type VNextChartPalette } from "../vnext/theme";
import { t } from "../i18n";

use([BarChart, CandlestickChart, CustomChart, LineChart, ScatterChart, DataZoomComponent, GridComponent, LegendComponent, TooltipComponent, LabelLayout, CanvasRenderer]);

/** The visible part of a time axis, as point indices, from `useTimeWindow`. */
export interface TimeControl {
  start: number;
  end: number;
  onMove: (next: { start: number; end: number }) => void;
  onKeyDown: (event: KeyboardEvent<HTMLElement>) => void;
}

interface EChartProps {
  option: EChartsOption;
  className?: string;
  ariaLabel?: string;
  onClick?: (params: unknown) => void;
  style?: CSSProperties;
  /** Makes the time axis movable by wheel, drag, slider and keyboard. */
  time?: TimeControl;
  /** The index on the time axis under the pointer, and null once the pointer leaves. */
  onPointer?: (index: number | null) => void;
  /** A day the crosshair and the hover box are put on from the keyboard; null or absent: the pointer alone moves them. */
  cursor?: number | null;
  /** What the keys do, where it is not what the time axis does by itself. */
  keys?: string;
  /** Given the chart itself, for what has to know where on the canvas a value stands. */
  handle?: MutableRefObject<EChartsType | null>;
}

export function EChart({
  option,
  className,
  ariaLabel = t("QuantAgent 数据图表"),
  onClick,
  style,
  time,
  onPointer,
  cursor = null,
  keys,
  handle,
}: EChartProps): JSX.Element {
  const palette = useVNextChartPalette();
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<EChartsType | null>(null);
  const [textSize, setTextSize] = useState(12);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return undefined;
    const chart = init(container, undefined, { renderer: "canvas" });
    chartRef.current = chart;
    if (handle) handle.current = chart;
    const fit = (): void => {
      chart.resize();
      setTextSize(parseFloat(getComputedStyle(container).fontSize) || 12); // the scale of tokens.css, which a canvas cannot read
    };
    const observer = new ResizeObserver(fit);
    observer.observe(container);
    const redraw = () => chart.resize(); // a canvas keeps the fallback font until it is drawn again
    document.fonts?.addEventListener("loadingdone", redraw);
    return () => {
      document.fonts?.removeEventListener("loadingdone", redraw);
      observer.disconnect();
      chart.dispose();
      chartRef.current = null;
      if (handle) handle.current = null;
    };
  }, []);

  const movable = time !== undefined;
  const themedOption = useMemo(() => applyWorkstationTheme(option, palette, movable, textSize), [movable, option, palette, textSize]);

  useEffect(() => {
    chartRef.current?.setOption({
      textStyle: {
        fontFamily: '"Inter Variable", "Noto Sans SC Variable", "Microsoft YaHei", "PingFang SC", sans-serif',
        color: palette.text,
        fontSize: textSize,
      },
      ...themedOption,
    } as EChartsCoreOption, { notMerge: true });
  }, [palette.text, textSize, themedOption]);

  // The window is applied on its own: rebuilding the chart for it would end the
  // drag that moves it. A rebuild for another reason gets the window back here.
  const { start, end, onMove } = time ?? {};
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || start === undefined || end === undefined) return;
    const shown = shownWindow(chart);
    if (shown.start !== start || shown.end !== end) chart.dispatchAction({ type: "dataZoom", startValue: start, endValue: end }, { silent: true });
  }, [end, start, themedOption]);

  // Placed again after a rebuild and after the window moved.
  useEffect(() => {
    if (cursor !== null) chartRef.current?.dispatchAction({ type: "showTip", seriesIndex: 0, dataIndex: cursor });
  }, [cursor, end, start, themedOption]);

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
    if (!chart || !onPointer) return undefined;
    const point = (event: unknown): void => {
      const axis = (event as { axesInfo?: Array<{ axisDim: string; value: unknown }> }).axesInfo?.find(({ axisDim }) => axisDim === "x");
      if (typeof axis?.value === "number") onPointer(axis.value);
    };
    const leave = (): void => onPointer(null);
    chart.on("updateAxisPointer", point);
    chart.on("globalout", leave);
    return () => {
      chart.off("updateAxisPointer", point);
      chart.off("globalout", leave);
    };
  }, [onPointer]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !onMove) return undefined;
    const handler = (): void => onMove(shownWindow(chart));
    chart.on("datazoom", handler);
    return () => {
      chart.off("datazoom", handler);
    };
  }, [onMove]);

  return (
    <div
      ref={containerRef}
      className={`chart ${className ?? ""}`}
      role={time ? "application" : "img"}
      tabIndex={time ? 0 : undefined}
      aria-label={time ? t("{0}；滚轮缩放，拖动平移；键盘：{1}", ariaLabel, keys ?? t("左右键平移，加减号缩放，End 最新，Home 全部")) : ariaLabel}
      onKeyDown={time?.onKeyDown}
      style={style}
    />
  );
}

/** A category axis reports its window as point indices. */
function shownWindow(chart: EChartsType): { start: number; end: number } {
  const [zoom] = (chart.getOption() as { dataZoom: Array<{ startValue: number; endValue: number }> }).dataZoom;
  return { start: zoom.startValue, end: zoom.endValue };
}

type Options = Record<string, unknown>;

const part = (value: unknown, key: string): Options => {
  const child = (value as Options | undefined)?.[key];
  return child && typeof child === "object" ? child as Options : {};
};

/** Every chart wears the active theme; a page only chooses its series colours. */
function applyWorkstationTheme(option: EChartsOption, palette: VNextChartPalette, movable: boolean, fontSize: number): EChartsOption {
  const line = (value: unknown, key: string, color: string): Options => ({ ...part(value, key), lineStyle: { ...part(part(value, key), "lineStyle"), color } });
  const area = (color: string): Options => ({ lineStyle: { color }, areaStyle: { color } });
  const themeAxis = (axis: unknown): unknown => {
    if (Array.isArray(axis)) return axis.map(themeAxis);
    return axis && {
      ...axis,
      axisLabel: { hideOverlap: true, ...part(axis, "axisLabel"), color: palette.text, fontSize },
      nameTextStyle: { ...part(axis, "nameTextStyle"), color: palette.muted, fontSize },
      axisLine: line(axis, "axisLine", palette.axis),
      splitLine: line(axis, "splitLine", palette.grid),
    };
  };
  return {
    ...option,
    backgroundColor: "transparent",
    tooltip: { ...part(option, "tooltip"), backgroundColor: palette.surface, borderColor: palette.axis, textStyle: { color: palette.ink, fontSize: fontSize + 1 } },
    // Above the plot: ECharts would put it at the bottom, on top of the dates.
    legend: option.legend ? { top: 0, left: 0, itemWidth: 16, itemHeight: 2, ...part(option, "legend"), textStyle: { fontSize, color: palette.text } } : undefined,
    xAxis: themeAxis(option.xAxis),
    yAxis: themeAxis(option.yAxis),
    dataZoom: movable ? [
      // The wheel only zooms and the left button only pans; a finger moving up or
      // down scrolls the page, which `preventDefault` on every move would block.
      { type: "inside", xAxisIndex: "all", zoomOnMouseWheel: true, moveOnMouseMove: true, moveOnMouseWheel: false, preventDefaultMouseMove: false },
      {
        // ECharts does not count its extra handle in the height, which cut the slider off.
        type: "slider", xAxisIndex: "all", bottom: 2, height: 16, moveHandleSize: 0, showDetail: false, borderColor: palette.axis, backgroundColor: palette.surface,
        textStyle: { color: palette.text }, dataBackground: area(palette.grid), selectedDataBackground: area(palette.selected),
      },
    ] : undefined,
  } as EChartsOption;
}
