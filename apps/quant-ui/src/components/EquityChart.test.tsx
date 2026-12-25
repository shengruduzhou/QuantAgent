import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { EChartsOption } from "echarts";
import { afterEach, expect, test, vi } from "vitest";
import { VNextThemeContext } from "../vnext/theme";
import type { TimeControl } from "./EChart";
import { EquityChart, formatDrawdownAxis } from "./EquityChart";

let latest: EChartsOption = {};
let time: TimeControl;
vi.mock("./EChart", () => ({ EChart: (props: { option: EChartsOption; time: TimeControl }) => { latest = props.option; time = props.time; return <div role="application" onKeyDown={props.time.onKeyDown} />; } }));
afterEach(() => cleanup());

const points = Array.from({ length: 40 }, (_, index) => ({ datetime: `2026-01-${String(index + 1).padStart(2, "0")}`, nav: 1_000_000 + index, drawdown: -index / 600, benchmarkNav: 1 + index / 100 }));

test("drawdown axis: percent labels, two ticks, enough height not to overlap", () => {
  render(<EquityChart points={points} />);
  const yAxes = latest.yAxis as Array<Record<string, any>>;
  expect(yAxes.map((axis) => axis.name)).toEqual(["净值（元）", "组合累计多出", "回撤"]); // each pane says its quantity and unit
  const drawdown = yAxes[2];
  expect(drawdown.splitNumber).toBe(2);
  expect(drawdown.max).toBe(0);
  expect(drawdown.axisLabel.formatter(-0.0609)).toBe("-6.1%");
  expect(drawdown.axisLabel.formatter(-0.2)).toBe("-20%");
  expect(drawdown.axisLabel.hideOverlap).toBe(true);
  const grids = latest.grid as Array<Record<string, string>>;
  const ends = grids.map(({ top, height }) => parseFloat(top) + parseFloat(height));
  expect(parseFloat(grids[1].top)).toBeGreaterThan(ends[0]);
  expect(parseFloat(grids[2].top)).toBeGreaterThan(ends[1]);
  expect(ends[2]).toBeLessThan(93); // room for the dates and the slider
  expect(formatDrawdownAxis(0)).toBe("0%");
});

test("the benchmark starts at the portfolio's value and a withdrawn result loses its colour", () => {
  const { rerender } = render(<EquityChart points={points} />);
  const series = (): Array<Record<string, any>> => latest.series as Array<Record<string, any>>;
  expect(series().map((item) => item.name)).toEqual(["组合", "参考基准", "组合累计多出", "回撤"]);
  expect(series()[1].data[0]).toBe(series()[0].data[0]);
  const lead = (39 + 1_000_000) / 1_000_000 / 1.39 - 1; // the portfolio stood still while the benchmark gained 39%
  expect(series()[2].data[0]).toBe(0);
  expect(series()[2].data[39]).toBeCloseTo(lead, 10);
  const used = series()[0].lineStyle.color;
  rerender(<EquityChart points={points} withdrawn />);
  expect(series()[0].lineStyle.color).not.toBe(used);
  // Without a benchmark there is nothing to name in a legend.
  rerender(<EquityChart points={points.map((point) => ({ ...point, benchmarkNav: null }))} />);
  expect(series()).toHaveLength(2);
  expect((latest.legend as Record<string, unknown>).show).toBe(false);
});

test("the tooltip prints the date once, then every line with its unit", () => {
  render(<EquityChart points={points} against="等权对照" />);
  const { formatter } = latest.tooltip as unknown as { formatter: (params: unknown) => HTMLElement };
  const box = formatter([{ dataIndex: 39 }, { dataIndex: 39 }, { dataIndex: 39 }, { dataIndex: 39 }]);
  expect([...box.children].map((line) => line.textContent)).toEqual(["2026-01-40", "组合：1,000,039 元", "等权对照：1,390,000 元", "组合累计多出：-28.05%", "回撤：-6.50%"]);
});

test("series colours come from the theme palette in every theme (no dark-only literals)", () => {
  for (const theme of ["night", "dawn", "day"] as const) {
    render(<VNextThemeContext.Provider value={theme}><EquityChart points={points} /></VNextThemeContext.Provider>);
    const text = JSON.stringify(latest);
    expect(text).not.toMatch(/#2f83ff|#f05a5a|#6f8798|#4c8dff|#75a9ff|rgba\((47|76|240),/i);
    cleanup();
  }
});

test("the curve moves from the keyboard, and the window stays while results over the same days are compared", () => {
  const { rerender } = render(<EquityChart points={points} />);
  expect(time).toMatchObject({ start: 0, end: 39 });
  fireEvent.keyDown(screen.getByRole("application"), { key: "+" });
  expect(time).toMatchObject({ start: 4, end: 34 });
  rerender(<EquityChart points={points.map((point) => ({ ...point, nav: point.nav * 2 }))} withdrawn />);
  expect(time).toMatchObject({ start: 4, end: 34 });
  rerender(<EquityChart points={points.slice(10)} />);
  expect(time).toMatchObject({ start: 0, end: 29 });
});
