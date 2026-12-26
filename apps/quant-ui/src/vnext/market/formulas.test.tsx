import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import type { EChartsOption } from "echarts";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { chartPalettes } from "../theme";
import { StockPage } from "./StockPage";
import { formulaSeries, placed } from "./formulaSeries";
import gloss from "./formulaGloss.json";
import { formulaColor, type FormulaResult } from "./formulas";

let drawn: EChartsOption = {};
vi.mock("../../components/EChart", () => ({
  EChart: ({ option, ariaLabel }: { option: EChartsOption; ariaLabel?: string }) => {
    drawn = option;
    return <div role="img" aria-label={ariaLabel} />;
  },
}));

const night = chartPalettes.night;
const DATES = ["2026-12-21", "2026-12-22", "2026-12-23"];
const BARS = DATES.map((datetime, index) => ({ datetime, symbol: "600000.SH", open: 10 + index, high: 13, low: 9, close: 11 + index, volume: 100, amount: 1, scale: 0.5 }));

const result: FormulaResult = {
  name: "试验", symbol: "600000.SH", computable: true, reason: null, ownerTitle: "试验副图", onPrice: false, lastDay: DATES[2], dates: DATES,
  lines: [
    { name: "风险线", values: [20, 40, 60], color: "COLORRED", width: 2, styles: [], drawn: true },
    { name: "吸筹信号", values: [0, 0, 1], color: null, width: 1, styles: ["NODRAW"], drawn: false },
  ],
  sticks: [{ color: "COLOR0000FF", width: 7, hollow: false, at: [0, 2], from: [11, 12], to: [10, 5] }], // the first from the upper end of its candle's body
  marks: [
    { index: 2, price: 12, ownerWord: "波段", kind: "text", icon: null, color: "COLORYELLOW", above: false },
    { index: 2, price: 11, ownerWord: "启动", kind: "text", icon: null, color: null, above: false },
  ],
  ownerCaptions: ["红阳/绿阴"], outputs: [{ name: "风险线", value: 60 }, { name: "吸筹信号", value: null }],
  signals: [{ date: DATES[2], ownerWord: "启动", icon: null, close: 13 }, { date: DATES[2], ownerWord: "波段", icon: null, close: 13 }],
  unknown: [{ name: "大盘资金", inputs: ["指数点位"], count: 2, from: DATES[0], to: DATES[1] }],
  notes: ["筹码分布是近似"],
};

const stock = { symbol: "600000.SH", name: "浦发银行", asOf: DATES[2], adjustment: "forward", snapshot: {}, valuation: {}, bars: BARS, barsThrough: DATES[2], factorsThrough: "2026-12-24", priceNotes: ["缺了 1 天"] };

function open(local: object = stock): void {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = decodeURIComponent(String(input));
    const data = url.includes("/market/formulas") ? [
      { name: "试验", computable: true, reason: null, ownerTitle: "试验副图", onPrice: false },
      { name: "分时雷达", computable: false, reason: "第 1 行：这是分时公式", ownerTitle: null, onPrice: false },
    ] : url.includes("/formula?name=试验") ? result : url.endsWith("/local") ? local : null;
    return new Response(JSON.stringify(data ? { status: "available", data, issues: [] }
      : { status: "unavailable", data: null, issues: [{ code: "source_not_connected", message: "没有密钥", recoverable: true }] }), { status: 200 });
  }));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={["/stock-replay?symbol=600000.SH"]}><StockPage /></MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
});

test("a formula that is switched on stands below the candles with its own words, values and gaps, and is remembered", async () => {
  open();
  const picker = await screen.findByRole("group", { name: "我的指标" });
  expect(screen.getByText("本机保存的历史，前复权，复权因子读到 2026-12-24")).toBeInTheDocument();
  expect(screen.getByText("缺了 1 天")).toBeInTheDocument();
  expect(screen.queryByText(/不复权：/)).toBeNull(); // adjusted prices are not called raw
  expect(screen.getByText("信号要到当天收盘后才知道。")).toBeInTheDocument();
  expect(screen.getByText(/^2026-05-19 以后的标记落在盲测期内/)).toBeInTheDocument();
  expect(screen.getByText("分时雷达：第 1 行：这是分时公式")).toBeInTheDocument();
  expect(screen.queryByRole("heading", { name: "最近的信号" })).toBeNull();

  fireEvent.click(await within(picker).findByRole("button", { name: "试验" }));
  const signals = await screen.findByRole("table", { name: "最近的信号" });
  // two words of one formula on one day stand in one row, with their sides
  expect(within(signals).getAllByRole("row").slice(1).map((row) => row.textContent)).toEqual(["2026-12-23买状态启动 · 波段试验13.0026.00"]); // adjusted, then as traded
  expect(localStorage.getItem("quantagent.stock.formulas.v1")).toBe('["试验"]');
  // said twice once a formula is on: above the chart, where it is read before any mark, and at the head of the list
  expect(document.querySelector(".kline-proof + .kline-box")).not.toBeNull();
  expect(screen.getAllByText("这些信号能不能赚钱，还没有人检验过。带“回测”二字的是公式自己的标记，不是回测结果。")).toHaveLength(2);
  expect(screen.getByText("「大盘资金」在 2026-12-21 到 2026-12-22 之间有 2 天算不出来：缺指数点位。")).toBeInTheDocument();
  expect(screen.getByText("筹码分布是近似")).toBeInTheDocument();
  // the day shown without a pointer is the last of the window; a hidden output has its value there too
  const readout = screen.getByRole("group", { name: "2026-12-23 的 试验 数值" });
  expect(readout).toHaveTextContent("试验波段启动风险线 60.00吸筹信号 1.00");
  expect(screen.getByRole("img", { name: "600000.SH K 线、成交量与指标 试验" })).toBeInTheDocument();
  expect((drawn.grid as unknown[]).length).toBe(3);
  // nothing says what a signal earned
  expect(document.body.textContent).not.toMatch(/胜率|命中|收益率/);
});

test("the tooltip names the day's marks and says that the volume is adjusted", async () => {
  localStorage.setItem("quantagent.stock.formulas.v1", '["试验"]');
  open();
  await screen.findByRole("table", { name: "最近的信号" });
  const { formatter } = drawn.tooltip as { formatter: (points: unknown) => HTMLElement };
  const tooltip = formatter([{ axisValue: DATES[2], dataIndex: 0 }]); // the date counts, not the index of a series with gaps
  expect(tooltip.firstElementChild).toHaveTextContent(DATES[2]);
  expect(screen.getByRole("group", { name: "2026-12-23 的成交量" })).toHaveTextContent("成交量（股，复权后） 100.00");
  expect(tooltip.textContent).toContain("试验：波段（状态） · 启动（买）");
});

test("without this machine's own history no formula is asked for", async () => {
  localStorage.setItem("quantagent.stock.formulas.v1", '["试验"]');
  open({ ...stock, factorsThrough: undefined, adjustment: "none" });
  expect(await screen.findByText("本机没有这只股票的历史日线，指标算不了。")).toBeInTheDocument();
  expect(await screen.findByRole("button", { name: "试验" })).toBeDisabled();
  expect(vi.mocked(fetch).mock.calls.some(([url]) => String(url).includes("/formula?"))).toBe(false);
});

type Series = { type: string; data: unknown[]; renderItem?: (params: unknown, api: unknown) => { shape: Record<string, number>; style: Record<string, string> } };

test("sticks, lines and marks are drawn as the formula says them", () => {
  const found = placed(result, ["2026-12-18", ...DATES]); // the chart can have a day the formula does not
  const bars = [{ ...BARS[0], datetime: "2026-12-18" }, ...BARS];
  const [sticks, line, marks] = formulaSeries(found, bars, night, 0, { words: true }) as unknown as Series[];
  expect(line.data).toEqual([null, 20, 40, 60]);
  expect(sticks.data).toEqual([[1, 11, 10, 1], [3, 12, 5, 0]]); // the first is its candle's body on a day that rose: hollow
  const api = (row: number[]) => ({ value: (at: number) => row[at], coord: ([x, y]: [number, number]) => [x * 10, 100 - y], size: () => [10, 1] });
  const body = sticks.renderItem?.(null, api([1, 11, 10, 1]));
  expect(body?.shape).toEqual({ x: 10 - 2.8, y: 89, width: 5.6, height: 1 });
  expect(body?.style).toEqual({ fill: night.surface, stroke: night.formula.blue, lineWidth: 1 });
  // a state is a neutral diamond at its anchor; the word to buy is a red arrow up under the candle's low (9)
  expect(marks).toMatchObject({ labelLayout: { hideOverlap: true } });
  expect(marks.data).toHaveLength(2);
  expect(marks.data[0]).toMatchObject({ value: [3, 12], symbol: "diamond", label: { show: true, position: "bottom", formatter: "波段" }, itemStyle: { color: night.text } });
  expect(marks.data[1]).toMatchObject({ value: [3, 9], label: { position: "bottom", formatter: "启动", color: night.positive }, itemStyle: { color: night.positive } });
  const below = formulaSeries(found, bars, night, 2, { words: false }) as unknown as Series[];
  expect(below[0].data).toEqual([[1, 11, 10, 0], [3, 12, 5, 0]]); // a panel has no candles to stand for
  expect(below[2].data[0]).toMatchObject({ label: { show: false } });
});

test("a formula's colour is the theme's colour of the same hue, as the owner's comments name it", () => {
  const shade = (code: string) => formulaColor(code, night);
  expect(["COLORRED", "COLOR00FFFF", "COLOR0000FF", "COLOR0080FF", "COLOR9900FF", "COLORBB00FF", "COLORFF00FF", "COLORFF8800", "COLOR008000", "COLORYELLOW"].map(shade))
    .toEqual([night.formula.red, night.formula.cyan, night.formula.blue, night.formula.blue, night.formula.purple, night.formula.purple,
      night.formula.magenta, night.formula.orange, night.formula.green, night.formula.yellow]);
  expect([shade("COLORWHITE"), shade("COLORF0F0F0"), shade("COLOR808080"), formulaColor(null, night, "x"), shade("COLORUNHEARD")])
    .toEqual([night.ink, night.ink, night.muted, "x", night.ink]);
  expect(Object.values(gloss.words).filter(({ en }) => /[\u3400-\u9fff]/.test(en))).toEqual([]);
});
