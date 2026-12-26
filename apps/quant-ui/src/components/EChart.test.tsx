import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { VNextThemeContext, chartPalettes } from "../vnext/theme";
import { EChart } from "./EChart";

const chart = vi.hoisted(() => ({ setOption: vi.fn(), getOption: vi.fn(), dispatchAction: vi.fn(), on: vi.fn(), off: vi.fn(), resize: vi.fn(), dispose: vi.fn() }));
vi.mock("echarts/core", () => ({ init: () => chart, use: () => undefined }));

afterEach(() => {
  cleanup();
  vi.clearAllMocks();
});

const shows = (startValue: number, endValue: number): void => { chart.getOption.mockReturnValue({ dataZoom: [{ startValue, endValue }] }); };

test("a chart takes its axis, legend, tooltip and slider colours from the theme and keeps the page's options", () => {
  const formatter = (value: number): string => String(value);
  const option = { xAxis: [{ type: "category" as const, axisLabel: { show: false } }], yAxis: { axisLabel: { formatter }, axisLine: { show: false } }, legend: { top: 2 }, series: [] };
  const show = (theme: "night" | "day"): JSX.Element => <VNextThemeContext.Provider value={theme}><EChart option={option} ariaLabel="图" time={{ start: 0, end: 9, onMove: vi.fn(), onKeyDown: vi.fn() }} /></VNextThemeContext.Provider>;
  shows(0, 9);
  const { rerender } = render(show("night"));
  rerender(show("day"));

  expect(screen.getByRole("application", { name: /^图；滚轮缩放，拖动平移；键盘：/ })).toHaveClass("chart");
  const [night, day] = chart.setOption.mock.calls.map(([value]) => value);
  for (const [drawn, palette] of [[night, chartPalettes.night], [day, chartPalettes.day]] as const) {
    expect(drawn.xAxis[0]).toMatchObject({ type: "category", axisLabel: { show: false, color: palette.text }, splitLine: { lineStyle: { color: palette.grid } } });
    expect(drawn.yAxis).toMatchObject({ axisLabel: { formatter, color: palette.text }, axisLine: { show: false, lineStyle: { color: palette.axis } } });
    expect(drawn.legend).toMatchObject({ top: 2, left: 0, textStyle: { color: palette.text } });
    expect(drawn.tooltip).toMatchObject({ backgroundColor: palette.surface, textStyle: { color: palette.ink } });
    // The wheel never pans, and a finger moving up or down still scrolls the page.
    expect(drawn.dataZoom[0]).toMatchObject({ type: "inside", zoomOnMouseWheel: true, moveOnMouseMove: true, moveOnMouseWheel: false, preventDefaultMouseMove: false });
    expect(drawn.dataZoom[1]).toMatchObject({ type: "slider", backgroundColor: palette.surface, moveHandleSize: 0 });
  }
});

test("a chart without a time window is a picture: no slider, no keyboard stop, no legend it did not ask for", () => {
  render(<EChart option={{ series: [] }} ariaLabel="图" />);
  expect(screen.getByRole("img", { name: "图" })).not.toHaveAttribute("tabindex");
  const [[drawn]] = chart.setOption.mock.calls;
  expect(drawn.dataZoom).toBeUndefined();
  expect(drawn.legend).toBeUndefined();
});

test("a chart is drawn again when a font arrives, and a closed one is not", () => {
  const fonts = new EventTarget();
  Object.defineProperty(document, "fonts", { configurable: true, value: fonts });
  const stops = vi.spyOn(ResizeObserver.prototype, "disconnect");
  try {
    const { unmount } = render(<EChart option={{ series: [] }} ariaLabel="图" />);
    fonts.dispatchEvent(new Event("loadingdone"));
    expect(chart.resize).toHaveBeenCalledOnce();
    unmount();
    fonts.dispatchEvent(new Event("loadingdone"));
    expect(chart.resize).toHaveBeenCalledOnce();
    expect(stops).toHaveBeenCalledOnce();
    expect(chart.dispose).toHaveBeenCalledOnce();
  } finally {
    Reflect.deleteProperty(document, "fonts");
  }
});

test("the window moves without rebuilding the chart, and returns after a rebuild", () => {
  const onMove = vi.fn();
  const option = { series: [] };
  const at = (start: number, end: number, theme: "night" | "day" = "night"): JSX.Element => (
    <VNextThemeContext.Provider value={theme}><EChart option={option} time={{ start, end, onMove, onKeyDown: vi.fn() }} /></VNextThemeContext.Provider>
  );
  shows(0, 99);
  const { rerender } = render(at(0, 99));
  expect(chart.dispatchAction).not.toHaveBeenCalled();

  // A drag: the chart has moved itself and reports where it is.
  shows(20, 60);
  const [, moved] = chart.on.mock.calls.find(([name]) => name === "datazoom") as [string, () => void];
  moved();
  expect(onMove).toHaveBeenCalledWith({ start: 20, end: 60 });
  rerender(at(20, 60));
  expect(chart.setOption).toHaveBeenCalledTimes(1);
  expect(chart.dispatchAction).not.toHaveBeenCalled();

  // A key press: the chart has to follow, without reporting it back as a move.
  rerender(at(25, 65));
  expect(chart.setOption).toHaveBeenCalledTimes(1);
  expect(chart.dispatchAction).toHaveBeenLastCalledWith({ type: "dataZoom", startValue: 25, endValue: 65 }, { silent: true });

  // Another theme rebuilds the chart, which then shows everything again.
  shows(0, 99);
  rerender(at(25, 65, "day"));
  expect(chart.setOption).toHaveBeenCalledTimes(2);
  expect(chart.dispatchAction).toHaveBeenCalledTimes(2);
});

test("a chart stops calling a page's handlers once the page has others, or is gone", () => {
  const handlers = () => ({ onClick: vi.fn(), onPointer: vi.fn(), onMove: vi.fn() });
  const at = ({ onClick, onPointer, onMove }: ReturnType<typeof handlers>): JSX.Element =>
    <EChart option={{ series: [] }} onClick={onClick} onPointer={onPointer} time={{ start: 0, end: 9, onMove, onKeyDown: vi.fn() }} />;
  shows(0, 9);
  const events = ["click", "updateAxisPointer", "globalout", "datazoom"];
  const { rerender, unmount } = render(at(handlers()));
  const first = chart.on.mock.calls.filter(([name]) => events.includes(name as string));
  expect(first.map(([name]) => name).sort()).toEqual([...events].sort());

  rerender(at(handlers()));
  for (const [name, handler] of first) expect(chart.off).toHaveBeenCalledWith(name, handler);
  const second = chart.on.mock.calls.filter(([name]) => events.includes(name as string)).slice(first.length);
  chart.off.mockClear();
  unmount();
  expect(second).toHaveLength(events.length);
  for (const [name, handler] of second) expect(chart.off).toHaveBeenCalledWith(name, handler);
});

test("the day the keyboard stands on is shown in the box of the chart", () => {
  shows(0, 9);
  const time = { start: 0, end: 9, onMove: vi.fn(), onKeyDown: vi.fn() };
  const { rerender } = render(<EChart option={{ series: [] }} ariaLabel="图" time={time} />);
  expect(chart.dispatchAction).not.toHaveBeenCalledWith(expect.objectContaining({ type: "showTip" }));
  rerender(<EChart option={{ series: [] }} ariaLabel="图" time={time} cursor={3} />);
  expect(chart.dispatchAction).toHaveBeenCalledWith({ type: "showTip", seriesIndex: 0, dataIndex: 3 });
});

