import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { Link, MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { StockPage } from "./StockPage";

vi.mock("../../components/EChart", () => ({ EChart: ({ ariaLabel }: { ariaLabel?: string }) => <div role="img" aria-label={ariaLabel} /> }));

const REASON = "行情来自同花顺 Fuyao，还没有填写它的密钥。";
const bars = Array.from({ length: 30 }, (_, index) => ({ datetime: `2026-11-${String(index + 1).padStart(2, "0")}`, symbol: "600519.SH", open: 10, high: 11, low: 9, close: 10 + index, volume: 1, amount: 1 }));
const overview = { symbol: "600519.SH", name: "贵州茅台", asOf: "2026-12-23T06:59:57.000Z", adjustment: "forward", snapshot: { lastPrice: 1439.5, changePercent: -1.25, open: 1450 }, valuation: { peTtm: null, pbMrq: 8.1 }, bars };

function Location(): JSX.Element {
  const { pathname, search } = useLocation();
  return <><output data-testid="location">{search}</output><output data-testid="page">{pathname}</output><Link to="/stock-replay?symbol=300750.SZ">另一只</Link></>;
}

/** `unheld`: what the server says about a stock that this machine has no prices of. */
function open(search: string, answers: Record<string, unknown>, unheld: Array<{ code: string; message: string }> = []): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const match = Object.keys(answers).find((key) => String(input).includes(key));
    const nothing = String(input).endsWith("/local") ? { status: "empty", data: null, issues: unheld } : null;
    return new Response(JSON.stringify(match ? { status: "available", data: answers[match], issues: [] } : nothing ?? { status: "unavailable", data: null, issues: [{ code: "source_not_connected", message: REASON, recoverable: true }] }), { status: 200 });
  });
  vi.stubGlobal("fetch", fetchMock);
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[`/stock-replay${search}`]}><StockPage /><Location /></MemoryRouter>
    </QueryClientProvider>,
  );
  return fetchMock;
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("asks for a stock instead of opening one nobody chose", async () => {
  const fetchMock = open("", {});
  expect(await screen.findByText("选择一只股票")).toBeInTheDocument();
  expect(fetchMock).not.toHaveBeenCalled();
});

test("a full code opens directly; a name lists the matches", async () => {
  open("", { "/search": { groups: [{ type: "factor", items: [] }, { type: "stock", items: [{ id: "600519.SH", type: "stock", label: "贵州茅台 600519.SH" }] }] }, "/market/stocks/": overview });
  const input = screen.getByLabelText("证券代码或名称");
  fireEvent.change(input, { target: { value: "000001.sz" } });
  fireEvent.click(screen.getByRole("button", { name: "查询" }));
  expect(screen.getByTestId("location")).toHaveTextContent("?symbol=000001.SZ");

  fireEvent.change(input, { target: { value: "茅台" } });
  fireEvent.click(screen.getByRole("button", { name: "查询" }));
  fireEvent.click(await screen.findByRole("button", { name: "贵州茅台 600519.SH" }));
  expect(screen.getByTestId("location")).toHaveTextContent("?symbol=600519.SH");
  expect(screen.queryByRole("group", { name: "匹配的股票" })).toBeNull();
  expect(input).toHaveValue("600519.SH");

  fireEvent.click(screen.getByRole("link", { name: "另一只" }));
  expect(input).toHaveValue("300750.SZ");
});

test("windows the history does not cover, and valuations the vendor omits, are missing", async () => {
  open("?symbol=600519.SH", { "/market/stocks/": overview });
  const strip = await screen.findByLabelText("决策指标");
  expect(within(strip).getByText("1,439.50")).toBeInTheDocument();
  expect(within(strip).getByText("12-23 涨跌 −1.25%")).toBeInTheDocument(); // the bar is not of today
  expect(within(strip).getByText("近 20 日涨跌").closest(".iw-metric")).toHaveTextContent("+105.26%");
  expect(within(strip).getByText("近 60 日涨跌").closest(".iw-metric")).toHaveTextContent("暂无");
  expect(screen.getByText("市盈率 TTM").closest("div")).toHaveTextContent("暂无");
  expect(screen.getByText("前复权")).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: "实时行情（同花顺）" })).toBeInTheDocument(); // with a key the card is the live quote
  expect(screen.getByText("截至 2026-12-23 14:59（北京时间）")).toBeInTheDocument();
});

test("a stock this machine has no prices of, and no vendor key: the reason, no numbers and the way to the key", async () => {
  open("?symbol=600519.SH", {});
  expect(await screen.findByText(`本机的日行情里没有这只股票。${REASON}`)).toBeInTheDocument();
  expect(screen.queryByLabelText("决策指标")).toBeNull();
  expect(screen.getByLabelText("证券代码或名称")).toHaveValue("600519.SH");
  fireEvent.click(screen.getByRole("button", { name: "填写密钥" }));
  expect(screen.getByTestId("page")).toHaveTextContent("/settings");
});

test("without the classification the industry is unknown for that reason", async () => {
  open("?symbol=600519.SH", { "600519.SH/local": { ...overview, asOf: "2026-12-24", flags: { st: false, limit: "none" }, industry: null, industryAsOf: null } });
  expect(await screen.findByText("行业：未知，读不到行业分类")).toBeInTheDocument();
});

test("a code nobody knows is said to be one; a key would not help, so nobody asks for it", async () => {
  const nowhere = "证券主表和 2026-12-25 的收盘快照里都没有 123456.SH。请核对代码，或者用名称查找。";
  open("?symbol=123456.SH", {}, [{ code: "unknown_symbol", message: nowhere }]);
  expect(await screen.findByText(nowhere)).toBeInTheDocument();
  expect(screen.getByText("没有找到这个代码")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "填写密钥" })).toBeNull();
  expect(screen.queryByText(new RegExp(REASON))).toBeNull();
});

test.each([
  ["2026-11-30", ["到 11-30。波动率", "到 11-30。最大回撤", "到 11-30", "到 11-30。最低 9.00", "到 11-30"]],
  ["2026-12-25", ["波动率", "最大回撤", "", "最低 9.00", ""]], // the bars end with the price
])("the windows name the day they end when the price is of a later one: bars through %s", async (barsThrough, details) => {
  open("?symbol=600519.SH", { "600519.SH/local": { ...overview, asOf: "2026-12-25", barsThrough, adjustment: "none", valuation: {} } });
  const strip = await screen.findByLabelText("决策指标");
  const [latest, ...windows] = [...strip.querySelectorAll(".iw-metric")].map((tile) => tile.querySelector("small")?.textContent ?? "");
  expect(latest).toBe("12-25 涨跌 −1.25%");
  windows.forEach((detail, index) => expect(detail).toMatch(new RegExp(`^${details[index]}${/(波动率|最大回撤)$/.test(details[index]) ? "" : "$"}`)));
});

test("without a vendor key the machine's own daily prices are drawn, and what they lack is said", async () => {
  const bank = { name: "银行", label: "银行", stocks: 42, up: 7, median: -0.0125, valueTraded: 1e9, date: "2026-12-21" };
  open("?symbol=600519.SH", { "600519.SH/local": { ...overview, asOf: "2026-12-21", barsThrough: "2026-12-21", adjustment: "none", valuation: {}, flags: { st: false, limit: "none" }, industry: bank } });
  const strip = await screen.findByLabelText("决策指标");
  expect(within(strip).getByText("1,439.50")).toBeInTheDocument();
  expect(screen.getByText("截至 2026-12-21")).toBeInTheDocument();
  expect(screen.getByText(/本机的日行情，截至 2026-12-21。不复权/)).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "行业：银行，12-21 涨跌幅中位数 −1.25%，42 只里 7 只上涨" })).toHaveAttribute("href", "/?industry=%E9%93%B6%E8%A1%8C#industries");
  expect(screen.getByRole("link", { name: "填写同花顺密钥" })).toHaveAttribute("href", "/settings");
  expect(screen.queryByText("市盈率 TTM")).toBeNull();
  expect(screen.queryByText(REASON)).toBeNull();
});

test.each([
  ["2026-12-24", overview.bars, /^日线截至 2026-12-24；最新价来自 2026-12-25 的收盘快照，图里还没有这一天。不复权/],
  [null, [], /^本机没有这只股票的历史日线，只有 2026-12-25 的收盘快照。不复权/],
])("a price that is newer than the stored bars says where it is from: %s", async (barsThrough, bars, said) => {
  open("?symbol=600519.SH", { "600519.SH/local": { ...overview, asOf: "2026-12-25", barsThrough, bars, adjustment: "none", valuation: {} } });
  await screen.findByLabelText("决策指标");
  expect(screen.getByText((_, element) => element?.tagName === "SPAN" && said.test(element.textContent ?? ""))).toBeInTheDocument();
  if (!barsThrough) expect(screen.getByText("本机的日行情不跟踪这只股票。")).toBeInTheDocument();
});

test.each([
  [{ st: false, limit: "none" }, "ST：否没有涨停或跌停2026-12-24 收盘行业：未知，截至 2025-08-29 的申万分类里没有它", null],
  [{ st: true, limit: "up" }, "ST：是涨停2026-12-24 收盘行业：未知，截至 2025-08-29 的申万分类里没有它", "up"],
  [{ st: null, limit: "down" }, "ST：没有带日期的证据跌停2026-12-24 收盘行业：未知，截至 2025-08-29 的申万分类里没有它", "down"],
  [{ st: false, limit: null }, "ST：否涨停或跌停：未知2026-12-24 收盘行业：未知，截至 2025-08-29 的申万分类里没有它", null],
  [undefined, "本机的日行情里没有这只股票，不知道它是不是 ST、有没有涨停或跌停。", null],
])("ST and price limit of the last local bar are said with its date, with or without a key: %#", async (flags, shown, market) => {
  open("?symbol=600519.SH", { "600519.SH/local": { ...overview, asOf: "2026-12-24", flags, industry: null, industryAsOf: "2025-08-29" }, "600519.SH/overview": overview });
  const head = (await screen.findByRole("heading", { name: "贵州茅台 600519.SH" })).parentElement!;
  // the newest price and its day stand between the name and what the exchange said of the last stored session
  await vi.waitFor(() => expect(head).toHaveTextContent(`贵州茅台 600519.SH最新价 1,439.50 12-23 涨跌 −1.25%${shown}`));
  expect(head.querySelector("[data-market]")?.getAttribute("data-market") ?? null).toBe(market);
});
