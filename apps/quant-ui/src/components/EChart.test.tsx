import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { VNextThemeContext, chartPalettes } from "../vnext/theme";
import { EChart } from "./EChart";

const chart = vi.hoisted(() => ({ setOption: vi.fn(), on: vi.fn(), off: vi.fn(), resize: vi.fn(), dispose: vi.fn() }));
vi.mock("echarts/core", () => ({ init: () => chart, use: () => undefined }));

afterEach(cleanup);

test("a chart takes its axis, legend, tooltip and slider colours from the theme and keeps the page's options", () => {
  const formatter = (value: number): string => String(value);
  const option = { xAxis: [{ type: "category" as const, axisLabel: { show: false } }], yAxis: { axisLabel: { formatter }, axisLine: { show: false } }, legend: { top: 2 }, dataZoom: [{ type: "slider" as const, height: 18 }], series: [] };
  const show = (theme: "night" | "day"): JSX.Element => <VNextThemeContext.Provider value={theme}><EChart option={option} ariaLabel="图" /></VNextThemeContext.Provider>;
  const { rerender } = render(show("night"));
  rerender(show("day"));

  expect(screen.getByRole("img", { name: "图" })).toHaveClass("chart");
  const [night, day] = chart.setOption.mock.calls.map(([value]) => value);
  for (const [drawn, palette] of [[night, chartPalettes.night], [day, chartPalettes.day]] as const) {
    expect(drawn.xAxis[0]).toMatchObject({ type: "category", axisLabel: { show: false, color: palette.text }, splitLine: { lineStyle: { color: palette.grid } } });
    expect(drawn.yAxis).toMatchObject({ axisLabel: { formatter, color: palette.text }, axisLine: { show: false, lineStyle: { color: palette.axis } } });
    expect(drawn.legend).toEqual({ top: 2, textStyle: { color: palette.text } });
    expect(drawn.tooltip).toMatchObject({ backgroundColor: palette.tooltip, textStyle: { color: palette.tooltipText } });
    expect(drawn.dataZoom[0]).toMatchObject({ type: "slider", height: 18, backgroundColor: palette.slider });
  }
});
