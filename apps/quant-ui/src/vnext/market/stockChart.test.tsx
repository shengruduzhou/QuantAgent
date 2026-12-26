import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import type { EChartsOption } from "echarts";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { KlineBar } from "../../api/types";
import type { TimeControl } from "../../components/EChart";
import { chartPalettes } from "../theme";
import { chartLayout } from "./chartLayout";
import { MarketCandlestickChart } from "./MarketCandlestickChart";
import { SignalTable } from "./SignalTable";
import { StockPage } from "./StockPage";
import { formulaSeries, placed } from "./formulaSeries";
import { sideOf, type FormulaResult } from "./formulas";

/** What a reader of 同花顺 expects of a stock's chart. */

let drawn: EChartsOption = {};
let time: TimeControl;
let pointTo: (index: number | null) => void = () => undefined;
let crosshair: number | null = null;
vi.mock("../../components/EChart", () => ({
  EChart: (props: { option: EChartsOption; ariaLabel?: string; time: TimeControl; cursor?: number | null; onPointer?: (index: number | null) => void }) => {
    drawn = props.option;
    time = props.time;
    crosshair = props.cursor ?? null;
    pointTo = props.onPointer ?? (() => undefined);
    return <div role="application" aria-label={props.ariaLabel} tabIndex={0} onKeyDown={props.time?.onKeyDown} />;
  },
}));

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
});

const night = chartPalettes.night;

function days(count: number): string[] {
  return Array.from({ length: count }, (_, index) => new Date(Date.UTC(2020, 0, 1 + index)).toISOString().slice(0, 10));
}

function bars(count: number, scale = 1): KlineBar[] {
  return days(count).map((datetime, index) => ({ datetime, symbol: "600000.SH", open: 10 + index / 1000, high: 12 + index / 1000, low: 8 + index / 1000, close: 11 + index / 1000, volume: 100, amount: 1, scale }) as KlineBar);
}

const flat = (value: number, count: number): number[] => Array(count).fill(value);
const line = (name: string, count: number, width = 1): FormulaResult["lines"][number] => ({ name, values: flat(9, count), color: "COLORRED", width, styles: [], drawn: true });

function formula(count: number, more: Partial<FormulaResult> = {}): FormulaResult {
  return {
    name: "操盘线压力", symbol: "600000.SH", computable: true, reason: null, onPrice: true, lastDay: days(count)[count - 1], dates: days(count),
    lines: [], sticks: [], marks: [], ownerCaptions: [], outputs: [], signals: [], unknown: [], notes: [], ...more,
  };
}

type Series = { type: string; name?: string; z?: number; data: Array<Record<string, unknown>>; lineStyle?: { width: number } };
const series = (): Series[] => drawn.series as unknown as Series[];
const key = (name: string, modifiers = {}): boolean => fireEvent.keyDown(screen.getByRole("application"), { key: name, ...modifiers });

test("the icon says the side, and a text without one is read from the table; an unknown word is a state", () => {
  expect([1, 9, 23].map((icon) => sideOf({ icon, ownerWord: "清" }))).toEqual(["buy", "buy", "buy"]);
  expect([2, 8, 15].map((icon) => sideOf({ icon, ownerWord: "买" }))).toEqual(["sell", "sell", "sell"]);
  expect(sideOf({ icon: 7, ownerWord: "买" })).toBe("state");
  expect([sideOf({ icon: null, ownerWord: "加速" }), sideOf({ icon: null, ownerWord: "硬止损" }), sideOf({ icon: null, ownerWord: "蓄势" }), sideOf({ icon: null, ownerWord: "没见过" })])
    .toEqual(["buy", "sell", "state", "state"]);

  const mark = (ownerWord: string, icon: number, price: number) => ({ index: 1, price, ownerWord, kind: "text" as const, icon, color: "COLORYELLOW", above: false });
  const found = placed(formula(3, { marks: [mark("加", 1, 11), mark("减", 2, 9)] }), days(3));
  const [points] = formulaSeries(found, bars(3), night, 0, { words: true }) as unknown as Series[];
  // red arrow up under the low to buy, green arrow down over the high to sell, whatever colour and place the formula gave
  expect(points.data[0]).toMatchObject({ value: [1, 8.001], symbolOffset: [0, "60%"], itemStyle: { color: night.positive }, label: { position: "bottom" } });
  expect(points.data[1]).toMatchObject({ value: [1, 12.001], symbolOffset: [0, "-60%"], itemStyle: { color: night.negative }, label: { position: "top" } });
  expect(String(points.data[0].symbol)).not.toBe(String(points.data[1].symbol));
  const [dense] = formulaSeries(found, bars(3), night, 0, { words: false }) as unknown as Series[];
  expect(dense.data.map((point) => [point.symbol === points.data[0].symbol || point.symbol === points.data[1].symbol, (point.label as { show: boolean }).show]))
    .toEqual([[true, false], [true, false]]); // crowded marks lose their words, not their arrows
});

test("a word repeated on successive days is written once, and every day keeps its arrow", () => {
  const marks = [2, 3, 4, 6].map((index) => ({ index, price: 9, ownerWord: "卖压", kind: "text" as const, icon: 8, color: null, above: true }));
  const [points] = formulaSeries(placed(formula(8, { marks }), days(8)), bars(8), night, 2, { words: true }) as unknown as Series[];
  expect(points.data.map((point) => (point.label as { show: boolean }).show)).toEqual([true, false, false, true]);
});

test("lines lie under the candles, two pixels at most, and each can be switched off and is remembered", () => {
  const names = ["M5线", "M10线", "M20线", "M30线", "M60线", "操盘线", "生命线", "前高压力", "前低支撑", "筹码中位线"];
  const result = formula(30, { lines: names.map((name, index) => line(name, 30, index ? 3 : 1)), ownerCaptions: ["K线: 红阳/绿阴"] });
  const { unmount } = render(<MarketCandlestickChart bars={bars(30)} symbol="600000.SH" formulas={[result]} />);
  const lines = () => series().filter((one) => one.type === "line");
  const MAIN = ["操盘线", "生命线", "前高压力", "前低支撑", "筹码中位线"];
  expect(lines().map((one) => one.name)).toEqual(MAIN); // nobody has chosen yet: the main lines only
  fireEvent.click(screen.getByRole("button", { name: "全部线" }));
  // the names share one colour here, so their kinds differ; the main ones stay solid
  const kinds = () => new Map(lines().map((one) => [one.name, String((one.lineStyle as { type?: unknown }).type)]));
  expect(kinds().get("操盘线")).toBe("solid");
  expect(new Set([...kinds().values()]).size).toBe(4);
  expect(series()[0].z).toBeGreaterThan(Math.max(...lines().map((one) => one.z ?? 0)));
  expect(lines().map((one) => one.lineStyle?.width)).toEqual([1, 2, 2, 2, 2, 2, 2, 2, 2, 2]);
  const title = screen.getByRole("group", { name: `${days(30)[29]} 的主图数值` });
  const entry = within(title).getByRole("button", { name: /^M10线 9\.00$/ });
  expect(entry).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(entry);
  expect(entry).toHaveAttribute("aria-pressed", "false");
  expect(lines().map((one) => one.name)).not.toContain("M10线");

  const presets = screen.getByRole("group", { name: "操盘线压力 的线" });
  expect(presets).toHaveTextContent("K线: 阳/阴"); // the key to the candle colours stands with the legend
  fireEvent.click(within(presets).getByRole("button", { name: "主要线" }));
  expect(lines().map((one) => one.name)).toEqual(MAIN);
  fireEvent.click(within(presets).getByRole("button", { name: "只看K线和买卖点" }));
  expect(lines()).toEqual([]);
  unmount();
  render(<MarketCandlestickChart bars={bars(30)} symbol="600000.SH" formulas={[result]} />);
  expect(lines()).toEqual([]);
  fireEvent.click(screen.getByRole("button", { name: "全部线" }));
  expect(lines()).toHaveLength(10);
});

test("each pane's title line gives the values of the day under the pointer", () => {
  const below = formula(30, { name: "主力吸筹", onPrice: false, lines: [{ ...line("风险线", 30), values: days(30).map((_, index) => index) }],
    marks: [{ index: 4, price: 4, ownerWord: "吸", kind: "text", icon: 1, color: null, above: false }] });
  render(<MarketCandlestickChart bars={bars(30)} symbol="600000.SH" formulas={[below]} />);
  expect(screen.getByRole("group", { name: `${days(30)[29]} 的 主力吸筹 数值` })).toHaveTextContent("主力吸筹风险线 29.00");
  act(() => pointTo(4));
  expect(screen.getByRole("group", { name: `${days(30)[4]} 的 主力吸筹 数值` })).toHaveTextContent("主力吸筹吸风险线 4.00");
  expect(screen.getByRole("group", { name: `${days(30)[4]} 的主图数值` })).toHaveTextContent("开 10.00 高 12.00");
  expect(screen.getByRole("group", { name: `${days(30)[4]} 的成交量` })).toHaveTextContent("成交量（股） 100.00");
});

test("the price plot is at least 300 px (220 on a phone), the volume 80, a formula 130 (110) of lines besides its words, and the chart grows with them", () => {
  for (const [room, formulas, compact] of [[520, 1, false], [520, 2, false], [900, 0, false], [200, 2, true]] as const) {
    const { height, main, panes } = chartLayout(room, 48, 24, Array(formulas).fill(48), compact);
    expect(main.height).toBeGreaterThanOrEqual(compact ? 220 : 300);
    expect(panes).toHaveLength(formulas + 1);
    expect(panes[0].height).toBeGreaterThanOrEqual(80);
    for (const pane of panes.slice(1)) expect(pane.height).toBeGreaterThanOrEqual(compact ? 174 : 194);
    // every title stands above its own plot, with room between them for the axis label on the plot's edge, and under the one before it
    expect(main.top).toBe(main.head + 8);
    let bottom = main.top + main.height;
    for (const pane of panes) {
      expect(pane.title).toBeGreaterThanOrEqual(bottom);
      expect(pane.top).toBe(pane.title + pane.head + 8);
      bottom = pane.top + pane.height;
    }
    expect(height).toBeGreaterThan(bottom);
  }
  expect(chartLayout(2000, 48, 24, [], false).main.height).toBe(640); // a tall screen does not stretch the price
  // in the room of a 1440 x 900 window the price and the volume are whole
  const [volume] = chartLayout(520, 48, 24, [48], false).panes;
  expect(volume.top + volume.height).toBeLessThanOrEqual(520);
  const under = ["一叉定生死", "主力吸筹", "主力资金流入"].map((name) => formula(30, { name, onPrice: false, lines: [line("风险线", 30)] }));
  render(<MarketCandlestickChart bars={bars(30)} symbol="600000.SH" formulas={under} />);
  expect(screen.getByText("副图只放得下 3 个。现在没有显示：一叉定生死；关掉一个指标或成交量副图就能换上。")).toBeInTheDocument();
  expect(drawn.grid as unknown[]).toHaveLength(4);
  fireEvent.click(screen.getByRole("button", { name: "成交量副图" }));
  expect(screen.queryByText(/副图只放得下/)).toBeNull();
  expect(drawn.grid as unknown[]).toHaveLength(4);
});

test("the hover box names each formula's marks of the day and stays inside the chart", () => {
  const marks = [{ index: 2, price: 9, ownerWord: "启动", kind: "text" as const, icon: null, color: null, above: false }];
  render(<MarketCandlestickChart bars={bars(30)} symbol="600000.SH" formulas={[formula(30, { marks })]} />);
  const tooltip = drawn.tooltip as { confine: boolean; formatter: (points: unknown) => HTMLElement };
  expect(tooltip.confine).toBe(true);
  expect(tooltip.formatter([{ dataIndex: 2 }]).textContent).toContain("操盘线压力：启动（买）");
});

test("left and right move the crosshair a session, pull the window at its edge, and say the day; Shift pans", () => {
  const marks = [{ index: 298, price: 9, ownerWord: "启动", kind: "text" as const, icon: null, color: null, above: false }];
  render(<MarketCandlestickChart bars={bars(300)} symbol="600000.SH" formulas={[formula(300, { marks, lines: [line("操盘线", 300)] })]} />);
  key("ArrowLeft");
  expect(crosshair).toBe(298);
  expect(time).toMatchObject({ start: 50, end: 299 }); // the window stays
  const spoken = document.querySelector("[aria-live='polite'].sr-only");
  expect(spoken).toHaveTextContent(`${days(300)[298]}，开 10.30 高 12.30，低 8.30 收 11.30，操盘线压力：启动（买），操盘线 9.00`);
  expect(screen.getByRole("group", { name: `${days(300)[298]} 的主图数值` })).toBeInTheDocument();
  key("ArrowRight");
  key("ArrowRight");
  expect(crosshair).toBe(299); // the last day
  key("ArrowLeft", { shiftKey: true });
  expect(time).toMatchObject({ start: 45, end: 294 });
  act(() => time.onMove({ start: 100, end: 200 }));
  act(() => pointTo(100));
  key("ArrowLeft");
  expect(crosshair).toBe(99);
  expect(time).toMatchObject({ start: 99, end: 199 });
  act(() => pointTo(199));
  key("ArrowRight"); // and at the right edge
  expect(crosshair).toBe(200);
  expect(time).toMatchObject({ start: 100, end: 200 });
  expect(screen.getByText(/键盘：←→ 逐根移动十字线，Shift\+←→ 平移/)).toBeInTheDocument();
});

test("raw prices show no line or mark of a formula on the price, and say why; the whole history is logarithmic unless chosen", () => {
  const marks = [{ index: 2, price: 9, ownerWord: "启动", kind: "text" as const, icon: null, color: null, above: false },
    { index: 3, price: 12, ownerWord: "清", kind: "text" as const, icon: 2, color: null, above: true }];
  render(<MarketCandlestickChart bars={bars(1600, 0.5)} symbol="600000.SH" formulas={[formula(1600, { marks, lines: [line("操盘线", 1600, 2)] })]} />);
  const axis = () => (drawn.yAxis as Array<{ type?: string }>)[0];
  const candle = () => (series()[0].data as unknown as number[][])[0];
  expect(candle()).toEqual([10, 11, 8, 12]);
  expect(axis().type).toBeUndefined();
  // room under the lowest candle for the words of a buy mark, and over the highest for a sell mark
  const reach = axis() as unknown as { min: (extent: { min: number; max: number }) => number; max: (extent: { min: number; max: number }) => number };
  // 50 px under the lowest value and 46 px over the highest, whatever the plot's height
  const values = (drawn.grid as Array<{ height: number }>)[0].height - 50 - 46;
  expect(reach.min({ min: 10, max: 20 })).toBeCloseTo(10 - (10 * 50) / values);
  expect(reach.max({ min: 10, max: 20 })).toBeCloseTo(20 + (10 * 46) / values);
  fireEvent.click(screen.getByRole("button", { name: "不复权" }));
  expect(candle()).toEqual([20, 22, 16, 24]); // as traded: price over the factor
  expect(series().some((one) => one.name === "操盘线" || one.type === "scatter")).toBe(false);
  expect(series().map((one) => one.name)).toContain("MA20");
  expect(screen.getByText("不复权时不画主图指标的线和标记：公式是在前复权价上算的。")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "前复权" }));

  fireEvent.click(screen.getByRole("button", { name: "全部" }));
  expect(axis().type).toBe("log");
  // 1,600 days in view: one-pixel lines and no words
  expect(series().find((one) => one.name === "操盘线")?.lineStyle?.width).toBe(1);
  expect((series().find((one) => one.type === "scatter")?.data[0].label as { show: boolean }).show).toBe(false);
  fireEvent.click(screen.getByRole("button", { name: "普通坐标" }));
  expect(axis().type).toBeUndefined();
  fireEvent.click(screen.getByRole("button", { name: "60 日" }));
  fireEvent.click(screen.getByRole("button", { name: "全部" }));
  expect(axis().type).toBeUndefined(); // the reader has chosen
  expect(localStorage.getItem("quantagent.stock.log.v1")).toBe("false");
});

test("the signals: a run is one row with its days, newest first, filtered by formula and side, twenty at a time", () => {
  const dates = days(60);
  const signal = (at: number, ownerWord: string, icon: number | null = null) => ({ date: dates[at], ownerWord, icon, close: at });
  const pressure = formula(60, { name: "主力吸筹", signals: [signal(12, "卖压", 8), signal(13, "卖压", 8), signal(14, "卖压", 8), signal(16, "吸", 1)] });
  const many = formula(60, { name: "一叉定生死", signals: Array.from({ length: 24 }, (_, index) => signal(58 - 2 * index, "强", 9)) });
  render(<SignalTable results={[pressure, many]} />);
  const rows = () => within(screen.getByRole("table", { name: "最近的信号" })).getAllByRole("row").slice(1).map((row) => row.textContent);
  expect(rows()).toHaveLength(20);
  expect(rows()[0]).toBe(`${dates[58]}买强一叉定生死58.00`);
  expect(screen.getByRole("columnheader", { name: "收盘" })).toBeInTheDocument(); // bars without factors: one close, and no word of an adjustment
  fireEvent.click(screen.getByRole("button", { name: "显示更多（还有 6 行）" }));
  expect(rows()).toHaveLength(26);
  // the close of the day the signal appeared, and that of the run's last day beside it
  const run = `${dates[12]} → ${dates[14].slice(5)}，3 天卖卖压主力吸筹首日收盘 12.00末日收盘 14.00`;
  expect(rows()).toContain(run);
  expect(rows().map((row) => row?.slice(0, 10))).toEqual([...rows().map((row) => row?.slice(0, 10))].sort().reverse());
  fireEvent.change(screen.getByLabelText("出自指标"), { target: { value: "一叉定生死" } });
  expect(rows()).toHaveLength(20); // a filter starts at the first page again
  fireEvent.change(screen.getByLabelText("出自指标"), { target: { value: "" } });
  fireEvent.change(screen.getByLabelText("方向"), { target: { value: "sell" } });
  expect(rows()).toEqual([run]);
  fireEvent.change(screen.getByLabelText("出自指标"), { target: { value: "一叉定生死" } });
  expect(screen.getByText("没有符合条件的信号。")).toBeInTheDocument();
});

test.each([
  [{ state: "delisted", lastDay: "2026-09-03", since: "2026-10-23", marketDay: "2026-12-25" }, "已退市（最后交易日 2026-09-03）"],
  [{ state: "halted", lastDay: "2026-09-03", since: "2026-09-04", marketDay: "2026-12-25" }, "停牌或没有行情（自 2026-09-04 起）"],
])("a stock that does not trade is marked, its price is its last close and nothing of today is said of it: %#", async (trading, badge) => {
  const stock = { symbol: "600000.SH", name: "浦发银行", asOf: "2026-09-03", adjustment: "forward", snapshot: { lastPrice: 1 }, valuation: {},
    bars: bars(60), barsThrough: "2026-09-03", factorsThrough: "2026-12-24", trading, flags: { st: false, limit: null }, industry: null, industryAsOf: "2025-08-29" };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const data = url.endsWith("/local") ? stock : url.includes("/market/formulas") ? [] : null;
    return new Response(JSON.stringify(data ? { status: "available", data, issues: [] } : { status: "unavailable", data: null, issues: [{ code: "source_not_connected", message: "没有密钥", recoverable: true }] }), { status: 200 });
  }));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={["/stock-replay?symbol=600000.SH"]}><StockPage /></MemoryRouter>
    </QueryClientProvider>,
  );
  expect(await screen.findByText(badge)).toHaveAttribute("data-tone", "danger");
  const strip = screen.getByLabelText("决策指标");
  expect(within(strip).getByText("最后收盘价")).toBeInTheDocument();
  expect(within(strip).queryByText("最新价")).toBeNull();
  expect(strip).not.toHaveTextContent("波动率");
  expect(screen.queryByText(/行业/)).toBeNull();
});

test("switching a line of one formula off keeps what was chosen for another", () => {
  const two = ["主图一", "主图二"].map((name) => formula(30, { name, lines: [line(`${name}甲`, 30), line(`${name}乙`, 30)] }));
  render(<MarketCandlestickChart bars={bars(30)} symbol="600000.SH" formulas={two} />);
  fireEvent.click(screen.getByRole("button", { name: /^主图二甲/ }));
  fireEvent.click(screen.getByRole("button", { name: /^主图一乙/ }));
  const kept = JSON.parse(localStorage.getItem("quantagent.stock.lines.v1") ?? "{}") as Record<string, string[]>;
  expect(kept["主图二"]).toEqual(["主图二甲"]);
  expect(kept["主图一"]).toEqual(["主图一乙"]);
  expect(series().map((one) => one.name)).not.toContain("主图二甲");
});

test("stored choices that are not of the expected shape are set aside and the page opens", async () => {
  for (const key of ["formulas", "lines", "log", "volume"]) localStorage.setItem(`quantagent.stock.${key}.v1`, "{}");
  const stock = { symbol: "600000.SH", name: "浦发银行", asOf: "2026-09-03", adjustment: "forward", snapshot: { lastPrice: 1 }, valuation: {}, bars: bars(60), factorsThrough: "2026-12-24" };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const data = url.endsWith("/local") ? stock : url.includes("/market/formulas") ? [{ name: "主力吸筹", computable: true, reason: null }] : null;
    return new Response(JSON.stringify(data ? { status: "available", data, issues: [] } : { status: "unavailable", data: null, issues: [{ code: "source_not_connected", message: "没有密钥", recoverable: true }] }), { status: 200 });
  }));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={["/stock-replay?symbol=600000.SH"]}><StockPage /></MemoryRouter>
    </QueryClientProvider>,
  );
  expect(await screen.findByRole("button", { name: "主力吸筹" })).toHaveAttribute("aria-pressed", "false");
  expect(screen.getByRole("button", { name: "成交量副图" })).toHaveAttribute("aria-pressed", "true");
});


test("a narrow screen has no floating box: the day is read under the chart, signals first, and the buttons move it", () => {
  const width = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(360);
  try {
    const marks = [{ index: 20, price: 9, ownerWord: "启动", kind: "text" as const, icon: null, color: null, above: false }];
    render(<MarketCandlestickChart bars={bars(30)} symbol="600000.SH" formulas={[formula(30, { marks, lines: [line("操盘线", 30)] })]} />);
    expect((drawn.tooltip as { showContent?: boolean }).showContent).toBe(false);
    const readout = (): HTMLElement => document.querySelector(".kline-readout") as HTMLElement;
    expect(readout()).toHaveTextContent(days(30)[29]); // the last day until one is touched
    act(() => pointTo(20));
    act(() => pointTo(null)); // the finger is lifted: the day stays
    expect(readout()).toHaveTextContent(days(30)[20]);
    expect(readout().querySelector("dl > div")).toHaveTextContent("操盘线压力启动（买）");
    fireEvent.click(screen.getByRole("button", { name: "后一天" }));
    expect(readout()).toHaveTextContent(days(30)[21]);
    expect(crosshair).toBe(21);
  } finally {
    width.mockRestore();
  }
});

test("no header speaks of a day off the screen, and after the keys the day follows the pointer and stays where it left", () => {
  render(<MarketCandlestickChart bars={bars(300)} symbol="600000.SH" formulas={[formula(300, { lines: [line("操盘线", 300)] })]} />);
  const shownDay = (): string | null | undefined => document.querySelector(".kline-title > span")?.textContent;
  act(() => pointTo(280));
  act(() => time.onMove({ start: 100, end: 200 })); // dragged away from the pointed day
  expect(shownDay()).toBe(days(300)[200]);
  key("ArrowLeft");
  expect(crosshair).toBe(199);
  act(() => pointTo(150));
  act(() => pointTo(null));
  expect(shownDay()).toBe(days(300)[150]);
  expect(crosshair).toBe(150);
});

test("on a wide touch screen the two buttons stand on the day that is shown", () => {
  vi.stubGlobal("matchMedia", (media: string) => ({ matches: media === "(pointer: coarse)", addEventListener: () => undefined, removeEventListener: () => undefined }));
  render(<MarketCandlestickChart bars={bars(300)} symbol="600000.SH" />);
  act(() => pointTo(280));
  act(() => pointTo(null));
  act(() => time.onMove({ start: 100, end: 200 }));
  const step = document.querySelector(".kline-step") as HTMLElement;
  expect(step).toHaveTextContent(days(300)[200]);
  fireEvent.click(screen.getByRole("button", { name: "前一天" }));
  expect(step).toHaveTextContent(days(300)[199]);
});

test("the date field holds what is typed until Enter or leaving, then goes once", () => {
  const { rerender } = render(<MarketCandlestickChart bars={bars(600)} symbol="600000.SH" />);
  const field = screen.getByLabelText<HTMLInputElement>("跳到某一天");
  const typed = (value: string): void => {
    fireEvent.keyDown(field, { key: "1" });
    fireEvent.change(field, { target: { value } });
  };
  fireEvent.focus(field);
  // a date on the way to another: the month is already a whole date, the year is being written
  for (const half of ["2020-03-16", "0002-03-16", "0020-03-16", "0202-03-16"]) typed(half);
  expect(field.value).toBe("0202-03-16");
  expect(crosshair).toBeNull();
  expect(screen.getByText("把日期写完，再按回车")).toBeInTheDocument(); // the year is not whole yet
  typed(days(600)[100]);
  expect(field.value).toBe(days(600)[100]); // held as typed, and nothing has moved yet
  expect(crosshair).toBeNull();
  expect(screen.getByText("按回车跳到这一天")).toBeInTheDocument();
  fireEvent.keyDown(field, { key: "Enter" });
  expect(crosshair).toBe(100);
  expect(time).toMatchObject({ start: 0, end: 249 });
  expect(screen.queryByText("按回车跳到这一天")).toBeNull();
  // a date with a part taken out: Enter brings back the day that is shown
  typed("");
  expect(screen.getByText("把日期写完，再按回车")).toBeInTheDocument();
  fireEvent.keyDown(field, { key: "Enter" });
  expect(field.value).toBe(days(600)[100]);
  expect(crosshair).toBe(100);
  expect(screen.queryByText("把日期写完，再按回车")).toBeNull();
  typed("0202-05-05");
  fireEvent.keyDown(field, { key: "Enter" });
  expect(field.value).toBe(days(600)[100]);
  // the pointer moved on while the field kept its day: Enter goes back there
  act(() => pointTo(200));
  expect(screen.getByText("按回车跳到这一天")).toBeInTheDocument();
  act(() => pointTo(null));
  fireEvent.keyDown(field, { key: "Enter" });
  expect(crosshair).toBe(100);
  act(() => time.onMove({ start: 200, end: 449 }));
  fireEvent.blur(field); // leaving does not go there a second time
  expect(time).toMatchObject({ start: 200, end: 449 });
  // left without a change: nothing moves
  fireEvent.focus(field);
  fireEvent.blur(field);
  expect(time).toMatchObject({ start: 200, end: 449 });
  // before the listing: the first day; after the last bar: the last one
  fireEvent.focus(field);
  typed("1999-05-05");
  fireEvent.blur(field);
  expect(crosshair).toBe(0);
  expect(field.value).toBe(days(600)[0]);
  fireEvent.focus(field);
  typed("2099-01-01");
  fireEvent.blur(field);
  expect(crosshair).toBe(599);
  // a day picked in the calendar comes without a key and is gone to at once
  fireEvent.focus(field);
  fireEvent.pointerDown(field);
  fireEvent.change(field, { target: { value: days(600)[50] } });
  expect(crosshair).toBe(50);
  fireEvent.blur(field);
  rerender(<MarketCandlestickChart bars={bars(600)} symbol="600000.SH" jump={{ date: days(600)[300], at: 1 }} />);
  expect(crosshair).toBe(300);
  expect(time).toMatchObject({ start: 176, end: 425 });
});

test("a row of the list goes to the first day of its run, and shows the close it traded at beside the adjusted one", () => {
  const dates = days(60);
  const signal = (at: number) => ({ date: dates[at], ownerWord: "卖压", icon: 8, close: at });
  const onPick = vi.fn();
  render(<SignalTable results={[formula(60, { name: "主力吸筹", signals: [signal(12), signal(13), signal(14)] })]} onPick={onPick} traded={(date) => (date === dates[12] ? 24 : 28)} />);
  const table = screen.getByRole("table", { name: "最近的信号" });
  expect(within(table).getByRole("columnheader", { name: "收盘（不复权）" })).toBeInTheDocument();
  expect(within(table).getAllByRole("row")[1]).toHaveTextContent("首日收盘 12.00末日收盘 14.00首日收盘 24.00末日收盘 28.00");
  fireEvent.click(within(table).getByRole("button"));
  expect(onPick).toHaveBeenCalledWith(dates[12]);
});

test("the box beside the crosshair says only what the rows do not, and stands beside its day", () => {
  render(<MarketCandlestickChart bars={bars(30)} symbol="600000.SH" exDates={[{ date: days(30)[2], cash: 2.58, bonus: 0.3, transfer: null }]} />);
  const tooltip = drawn.tooltip as { formatter: (points: unknown) => HTMLElement; position: (point: number[], a: unknown, b: unknown, c: unknown, size: unknown) => number[] };
  const said = tooltip.formatter([{ dataIndex: 2 }]).textContent;
  expect(said).toContain("除权除息：每 10 股派 25.80 元、送 3.00 股"); // as the notices state it, per ten shares
  expect(said).not.toMatch(/开 |成交/);
  const size = { contentSize: [200, 100], viewSize: [1000, 600] };
  expect(tooltip.position([300, 50], null, null, null, size)[0]).toBe(320); // right of the day
  expect(tooltip.position([900, 50], null, null, null, size)[0]).toBe(680); // or left of it
});
