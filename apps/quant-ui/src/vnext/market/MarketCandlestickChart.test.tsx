import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { EChartsOption } from "echarts";
import { afterEach, describe, expect, test, vi } from "vitest";
import type { KlineBar } from "../../api/types";
import type { TimeControl } from "../../components/EChart";
import { VNextThemeContext, chartPalettes } from "../theme";
import { MarketCandlestickChart } from "./MarketCandlestickChart";

/**
 * How a reader moves a time series (docs/UI.md section 1), tested on the
 * component the /stock-replay route renders. Wheel and drag are in EChart.test.
 */

let latestOption: EChartsOption = {};
let time: TimeControl;

vi.mock("../../components/EChart", () => ({
  EChart: (props: { option: EChartsOption; ariaLabel?: string; time: TimeControl }) => {
    latestOption = props.option;
    time = props.time;
    return <div role="application" aria-label={props.ariaLabel} tabIndex={0} onKeyDown={props.time.onKeyDown} />;
  },
}));

afterEach(() => cleanup());

function createBars(count: number, symbol = "000001.SZ"): KlineBar[] {
  const start = new Date("2025-01-01T00:00:00Z");
  return Array.from({ length: count }, (_, index) => {
    const date = new Date(start);
    date.setUTCDate(start.getUTCDate() + index);
    const close = 10 + index / 100;
    return { datetime: date.toISOString(), symbol, open: close - 0.05, high: close + 0.1, low: close - 0.1, close, volume: 1_000_000 + index };
  });
}

const userMovesTo = (start: number, end: number): void => act(() => time.onMove({ start, end }));

describe("MarketCandlestickChart", () => {
  test("keeps the reader's window across a theme change and a refetch, and says which days it shows", () => {
    const bars = createBars(300);
    const { rerender } = render(<VNextThemeContext.Provider value="night"><MarketCandlestickChart bars={bars} symbol="000001.SZ" /></VNextThemeContext.Provider>);
    expect(screen.getByText(/滚轮只缩放，左键拖拽只平移/)).toBeInTheDocument();
    const drawn = latestOption;
    userMovesTo(30, 90);
    expect(time).toMatchObject({ start: 30, end: 90 });
    expect(screen.getByText(`${bars[30].datetime.slice(0, 10)} 至 ${bars[90].datetime.slice(0, 10)}，61 根`)).toBeInTheDocument();
    // Moving the window must not rebuild the chart: that ended every drag after its first step.
    expect(latestOption).toBe(drawn);
    // The preset range button is no longer shown as active once the window is manual.
    expect(screen.getByRole("button", { name: "1 年" })).toHaveAttribute("aria-pressed", "false");

    rerender(<VNextThemeContext.Provider value="day"><MarketCandlestickChart bars={bars} symbol="000001.SZ" /></VNextThemeContext.Provider>);
    expect(latestOption).not.toBe(drawn);
    expect(time).toMatchObject({ start: 30, end: 90 });
    rerender(<VNextThemeContext.Provider value="day"><MarketCandlestickChart bars={bars.map((bar) => ({ ...bar }))} symbol="000001.SZ" /></VNextThemeContext.Provider>);
    expect(time).toMatchObject({ start: 30, end: 90 });
  });

  test("a different instrument returns to the preset range", () => {
    const { rerender } = render(<MarketCandlestickChart bars={createBars(300)} symbol="000001.SZ" />);
    userMovesTo(30, 90);
    rerender(<MarketCandlestickChart bars={createBars(300, "600519.SH")} symbol="600519.SH" />);
    expect(time).toMatchObject({ start: 50, end: 299 });
  });

  test("the tooltip is text: nothing in it is read as HTML", () => {
    render(<MarketCandlestickChart bars={[{ ...createBars(1)[0], datetime: "<b>x</b>" }]} symbol="000001.SZ" />);
    const { formatter } = latestOption.tooltip as { formatter: (points: unknown) => HTMLElement };
    const tooltip = formatter([{ dataIndex: 0 }]);
    expect(tooltip.firstElementChild).toHaveTextContent("<b>x</b>");
    expect(tooltip.querySelector("b")).toBeNull();
    // the prices stand in the row above the chart and are not said a second time
    expect(tooltip.textContent).toContain("涨跌 —");
    expect(tooltip.textContent).not.toContain("开 9.95");
    expect(screen.getByRole("group", { name: "<b>x</b> 的主图数值" }).textContent).toContain("开 9.95　高 10.10低 9.90　收 10.00");
    expect(formatter([])).toBe("");
  });

  test("keyboard: human-scale pan, zoom, latest and all", () => {
    render(<MarketCandlestickChart bars={createBars(300)} symbol="000001.SZ" />);
    const press = (key: string, modifiers = {}): boolean => fireEvent.keyDown(screen.getByRole("application", { name: /000001.SZ K 线/ }), { key, ...modifiers });
    // The 1-year preset = last 250 bars.
    expect(time).toMatchObject({ start: 50, end: 299 });
    press("ArrowLeft", { shiftKey: true });
    expect(time).toMatchObject({ start: 45, end: 294 });
    press("PageUp");
    expect(time).toMatchObject({ start: 25, end: 274 });
    // The browser keeps its own shortcuts: Ctrl and + zooms the page, Alt and an arrow goes back.
    expect(press("+", { ctrlKey: true })).toBe(true);
    expect(press("ArrowLeft", { altKey: true })).toBe(true);
    expect(time).toMatchObject({ start: 25, end: 274 });
    expect(press("+")).toBe(false);
    expect(time.end - time.start + 1).toBe(195);
    press("End");
    expect(time).toMatchObject({ start: 105, end: 299 });
    press("ArrowRight", { shiftKey: true });
    expect(time).toMatchObject({ start: 105, end: 299 });
    press("Home");
    expect(time).toMatchObject({ start: 0, end: 299 });
    expect(screen.getByRole("button", { name: "全部" })).toHaveAttribute("aria-pressed", "true");
    press("-");
    expect(time).toMatchObject({ start: 0, end: 299 });
    for (let index = 0; index < 20; index += 1) press("+");
    expect(time.end - time.start + 1).toBe(20);
  });

  test("rise and fall, and the averages, can be told apart without colour", () => {
    render(<MarketCandlestickChart bars={createBars(130)} symbol="000001.SZ" />);
    const [candles, ...lines] = latestOption.series as Array<{ name: string; itemStyle: Record<string, string>; lineStyle: { type: string }; endLabel?: { show: boolean } }>;
    const { surface, positive, negative } = chartPalettes.night;
    expect(candles.itemStyle).toEqual({ color: surface, borderColor: positive, color0: negative, borderColor0: negative }); // hollow, filled
    expect(lines.slice(0, 3).map(({ name, lineStyle, endLabel }) => [name, lineStyle.type, endLabel?.show])).toEqual([["MA20", "solid", true], ["MA60", "dashed", true], ["MA120", "dotted", true]]);
    // their values stand in the row above the chart, and only there
    expect(document.querySelector(".kline-title")).toHaveTextContent("MA20 11.20MA60 11.00MA120 10.70");
    const { formatter } = latestOption.tooltip as { formatter: (points: unknown) => HTMLElement };
    expect(formatter([{ dataIndex: 60 }]).textContent).not.toContain("MA20");
  });

  test("the date stands in the tooltip and nowhere else at the crosshair", () => {
    render(<MarketCandlestickChart bars={createBars(30)} symbol="000001.SZ" />);
    expect((latestOption.xAxis as Array<{ axisPointer: unknown }>).map(({ axisPointer }) => axisPointer)).toEqual([{ label: { show: false } }, { label: { show: false } }]);
  });

  test("an unrecorded volume is a gap, and the volume bars start at zero", () => {
    const bars = createBars(30);
    bars[3] = { ...bars[3], volume: null };
    render(<MarketCandlestickChart bars={bars} symbol="000001.SZ" />);
    const volume = (latestOption.series as Array<{ name: string; data: Array<{ value: number | null }> }>).find((item) => item.name === "成交量");
    expect(volume?.data[3].value).toBeNull();
    expect((latestOption.yAxis as Array<{ min?: number }>)[1].min).toBe(0);
  });

  test("a range button replaces the manual window", () => {
    render(<MarketCandlestickChart bars={createBars(300)} symbol="000001.SZ" />);
    userMovesTo(10, 40);
    fireEvent.click(screen.getByRole("button", { name: "60 日" }));
    expect(time).toMatchObject({ start: 240, end: 299 });
  });
});
