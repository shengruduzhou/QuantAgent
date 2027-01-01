import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { ApiResponse, BacktestSummary } from "../api/types";
import { backtest } from "../test/backtest";
import { REGISTER } from "../test/register";
import { BacktestLabPage } from "./BacktestLabPage";

vi.mock("../components/EChart", () => ({ EChart: ({ ariaLabel }: { ariaLabel?: string }) => <div role="img" aria-label={ariaLabel} /> }));

const CLOCK = "在执行时钟修复之前生成，成交时点有误";
const QUESTION = "每周选 50 只股票，能不能跑赢等权组合？";
const old = backtest("old", { name: "v8.9 融合", standing: "withdrawn", standingReasons: [CLOCK], annualReturn: 0.386 });
const control = backtest("control", { name: "cycle32_e1/run1/r0", title: "可交易股票的等权组合", isReference: true, standing: "control", standingReasons: ["实验的对照组合，不是策略：裁决拿策略跟它比"], annualReturn: 0.1454, path: "runtime/reports/e1/r0/backtest" });
const strategy = backtest("strategy", {
  name: "cycle32_e1/run1/strategy", title: QUESTION, standing: "failed", standingReasons: ["没有达到预先登记的标准"], annualReturn: 0.168,
  preregistration: { experiment: "E1", verdict: "FAIL", sourcePath: "runtime/reports/e1/verdict.json", inconclusive: true, measure: null, excess: { point: 2.26, low: -6.9, high: 10.63 }, criteria: [{ id: "excess", label: "超额下限高于 0", passed: false, measured: "+2.26 个百分点，95% 区间 −6.90 到 +10.63" }] },
});
const ORDERS = {
  items: [{ id: "o1", datetime: "2020-01-03T00:00:00", symbol: "600519.SH", name: "贵州茅台", action: "BUY", price: 1078.5, quantity: 100, amount: null, cost: null, positionAfter: null, pnl: null, status: "rejected", reason: "insufficient_cash" }],
  total: 3282, page: 1, pageSize: 50, hasNext: true, issues: [],
  outcomes: [{ status: "filled", reason: null, count: 3270 }, { status: "rejected", reason: "insufficient_cash", count: 12 }],
};

function Location(): JSX.Element {
  return <output data-testid="location">{useLocation().search}</output>;
}

function open(runs: BacktestSummary[] | null, search = "", provenance?: ApiResponse<unknown>["provenance"], hybrid: unknown = null): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const data = url.includes("/factors/model-result") ? hybrid : url.includes("/register") ? REGISTER : url.includes("/equity") ? [{ datetime: "2020-01-02", nav: 1_000_000, drawdown: 0, benchmarkNav: 1 }] : url.includes("/trades") ? ORDERS : runs;
    return new Response(data === null && !url.includes("/factors/model-result") ? "{}" : JSON.stringify({ status: "ready", data, issues: [], provenance }), { status: data === null && !url.includes("/factors/model-result") ? 503 : 200, headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetchMock);
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[`/backtests${search}`]}><BacktestLabPage /><Location /></MemoryRouter>
    </QueryClientProvider>,
  );
  return fetchMock;
}

const list = (): Promise<HTMLElement> => screen.findByRole("table", { name: "回测列表" });
const chosen = (table: HTMLElement): (string | null)[] => within(table).getAllByRole("button", { pressed: true }).map((button) => button.firstChild!.textContent);

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("a list that may lack the newest runs says why, and from when it is", async () => {
  open([strategy], "", { indexedAt: "2026-12-26T02:20:00+00:00", refreshing: false, refreshFailed: true });
  await list();
  expect(screen.getByText("上一次重新读取结果文件失败，这里停在 2026-12-26 10:20（北京时间），可能缺最新的结果。")).toBeInTheDocument();
});

test("while the result files are being read the list asks again, and shows the run that came", async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    const provenance = { indexedAt: "2026-12-26T02:20:00+00:00", refreshing: true, refreshFailed: false };
    const runs = [strategy];
    const fetchMock = open(runs, "", provenance);
    expect(within(await list()).queryByRole("row", { name: /^可交易股票的等权组合/ })).toBeNull();
    runs.push(control);
    provenance.refreshing = false;
    await act(() => vi.advanceTimersByTimeAsync(2_100));
    expect(await within(await list()).findByRole("row", { name: /^可交易股票的等权组合/ })).toBeInTheDocument();
    const asked = (): number => fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/backtests")).length;
    const before = asked();
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(asked()).toBe(before); // the newest is there
  } finally {
    vi.useRealTimers();
  }
});

test("opens on a usable strategy: not a withdrawn run, not the equal-weight control", async () => {
  open([old, control, strategy]);
  const table = await list();
  expect(chosen(table)).toEqual([QUESTION]);
  // A withdrawn result is counted, but its number is not on the page.
  expect(within(table).queryByText("v8.9 融合")).toBeNull();
  expect(screen.queryByText("38.60%")).toBeNull();
  expect(screen.getByRole("button", { name: "显示作废 1" })).toBeInTheDocument();
  // The control is neither passed nor open, and the row of the strategy shows the control that decides, not the wider benchmark.
  expect(within(table).getByRole("row", { name: /^可交易股票的等权组合 .*对照/ })).toHaveTextContent("14.54%——");
  expect(within(table).getByRole("row", { name: new RegExp(`^${QUESTION.replace("？", "")}.*未通过，无法判定`) })).toHaveTextContent("16.80%14.54%+2.26");
  expect(table).not.toHaveTextContent("未裁决");
  expect(table).not.toHaveTextContent("12.00%");
  expect(within(table).getByText("cycle32_e1/run1/strategy").tagName).toBe("CODE"); // the code comes second
});

test("the verdict is told in the words of the register, which carry its limits", async () => {
  const limits = "通过，但有限制。每年多 4.52 个百分点，95% 区间 1.73 到 7.31。只做纸面跟踪。";
  open([backtest("fund", { ...strategy, id: "fund", standing: "passed", standingReasons: ["达到预先登记的标准"], conclusion: limits, preregistration: { ...strategy.preregistration!, experiment: "FUND", inconclusive: false, excess: { point: 4.52, low: 1.73, high: 7.31 } } })]);
  await list();
  const verdict = screen.getByRole("region", { name: "结论" });
  expect(verdict).toHaveTextContent(limits);
  expect(verdict).not.toHaveTextContent("达到预先登记的标准。"); // said once, with its limits
  // Its comparison is not the one of the goal, so the goal is not drawn beside it.
  expect(within(verdict).getByRole("figure")).toHaveAccessibleName("比等权组合每年多 +4.52 个百分点，95% 区间 +1.73 到 +7.31");
});

test("where the registered measure is not the difference of the two annualised returns, the page says so and gives both", async () => {
  // A tester subtracted 4.09 from 8.91 and got another number than the page.
  const folder = "runtime/research/FUND";
  const book = { path: `${folder}/strategy/backtest`, annualReturn: 0.0891, title: "只用财报选股？" };
  const fund = backtest("fund", { ...strategy, ...book, id: "fund", preregistration: { ...strategy.preregistration!, sourcePath: `${folder}/verdict.json`, measure: "每月对数收益之差的平均，乘以 12", excess: { point: 4.5203, low: 1.7258, high: 7.3053 } } });
  const against = { ...control, id: "fund-control", title: "同一批股票等权", path: `${folder}/benchmark/backtest`, annualReturn: 0.0409 };
  open([fund, against, strategy, control], "?run=fund");
  const table = await list();
  expect(within(table).getByRole("row", { name: /^只用财报选股/ })).toHaveTextContent("8.91%4.09%+4.52登记的算法；年化相减是 +4.82");
  expect(within(table).getByRole("row", { name: /^每周选 50 只股票/ })).toHaveTextContent(/16\.80%14\.54%\+2\.26−/); // this one subtracts, and nothing has to be said
  const figures = screen.getByRole("region", { name: "决策指标" });
  expect(figures).toHaveTextContent("+4.52对照 4.09%，裁决以它为准。这是登记的算法（每月对数收益之差的平均，乘以 12）；两个年化收益是复利，直接相减是 +4.82。");
  fireEvent.click(within(table).getByRole("button", { name: QUESTION }));
  await waitFor(() => expect(screen.getByRole("region", { name: "决策指标" })).toHaveTextContent("+2.26对照 14.54%，裁决以它为准年化收益"));
});

test("an advantage without every condition is neither a pass nor a failure", async () => {
  const criteria = [{ id: "lower", label: "区间下限高于 0", passed: true, measured: null }, { id: "growth", label: "年化收益至少高 10 个百分点", passed: false, measured: "高 6.50 个百分点" }];
  open([backtest("alpha", { ...strategy, id: "alpha", standing: "effective", standingReasons: ["优势大于零，但没有达到全部标准"], conclusion: null, preregistration: { ...strategy.preregistration!, experiment: "ALPHA", verdict: "EFFECTIVE", inconclusive: false, criteria, excess: { point: 5, low: 1, high: 9 } } })]);
  await list();
  const verdict = screen.getByRole("region", { name: "结论" });
  expect(verdict).toHaveTextContent("有效，但没有全部达标");
  expect(verdict).toHaveTextContent("优势大于零，但没有达到全部标准。");
  expect(within(within(verdict).getByRole("list", { name: "预先登记的标准" })).getAllByRole("listitem").map(({ textContent }) => textContent)).toEqual(["没达到年化收益至少高 10 个百分点高 6.50 个百分点", "达到区间下限高于 0"]);
});

test("the judged book stands beside the indexes and with its market risk sold, as a description", async () => {
  const beside = [["000300", 0.031, 8.4, 1.1, 15.9], ["000905", 0.052, 6.1, -0.4, 12.2], ["000852", 0.047, 6.6, 0.3, 12.7]] as const;
  open([control, { ...strategy, againstIndexes: {
    reserve: 0.25,
    beside: beside.map(([code, annualReturn, point, low, high]) => ({ code, annualReturn, maxDrawdown: 0.41, excess: { point, low, high }, behind: 0.123, beta: 0.9 })),
    sameCash: { annualReturn: 0.121, maxDrawdown: 0.165 },
    hedged: [{ id: "IC", annualReturn: 0.042, maxDrawdown: 0.091, beta: 0.03, discount: -5.41, fees: -0.17 }, { id: "IM_then", annualReturn: 0.031, maxDrawdown: 0.104, beta: 0.05, discount: -6.45, fees: -0.2 }],
  } }]);
  const region = await screen.findByRole("region", { name: "与指数相比" });
  expect(region).toHaveTextContent("只作描述，不参与裁决");
  const rows = within(within(region).getByRole("table", { name: "与指数相比" })).getAllByRole("row").map(({ textContent }) => textContent);
  expect(rows[2]).toBe("中证 5005.20%+6.1095% 区间 −0.40 到 +12.20−41.00%−12.30%0.90");
  // First the book itself, then with as much cash as the hedged account keeps: only against that row can the hedge be judged.
  const ways = within(within(region).getByRole("table", { name: "对冲市场风险之后" })).getAllByRole("row").map(({ textContent }) => textContent);
  expect(ways.slice(1)).toEqual(["不对冲16.80%−20.00%0.90——", "不对冲，同样留现金12.10%−16.50%0.72——", "一直卖出中证 500 期货4.20%−9.10%0.03−5.41−0.17", "2022 年 7 月起卖出中证 1000 期货，之前卖出中证 500 期货3.10%−10.40%0.05−6.45−0.20"]);
  expect(region).toHaveTextContent("另留相当于股票市值 25% 的现金作保证金，不计利息，所以只有 80% 是股票");
});

test("a run without such a comparison has no empty table, and a withdrawn one shows none", async () => {
  open([control, strategy, { ...strategy, id: "gone", standing: "withdrawn", againstIndexes: { reserve: 0.25, beside: [], sameCash: { annualReturn: 0, maxDrawdown: 0 }, hedged: [] } }], "?run=gone");
  await list();
  expect(screen.queryByRole("region", { name: "与指数相比" })).toBeNull();
  fireEvent.click(within(await list()).getAllByRole("button", { name: QUESTION })[0]!);
  expect(screen.queryByRole("region", { name: "与指数相比" })).toBeNull();
});

test("a withdrawn result shown on request carries its reason and struck-out figures", async () => {
  open([old, strategy]);
  await list();
  fireEvent.click(screen.getByRole("button", { name: "显示作废 1" }));
  const table = await list();
  // Showing the list does not change the subject.
  expect(chosen(table)).toEqual([QUESTION]);
  fireEvent.click(within(table).getByRole("button", { name: "v8.9 融合" }));

  expect(screen.getByTestId("location")).toHaveTextContent("?run=old");
  expect(screen.getByRole("note")).toHaveTextContent(`作废，数字不能引用。${CLOCK}`);
  expect(screen.getByLabelText("决策指标").closest("[data-withdrawn]")).toHaveAttribute("data-withdrawn", "true");
  expect(screen.getByRole("heading", { name: "净值与回撤（作废）" })).toBeInTheDocument();
  expect(await screen.findByRole("img", { name: /（作废）/ })).toBeInTheDocument();

  // Hiding withdrawn results leaves the withdrawn subject too.
  fireEvent.click(screen.getByRole("button", { name: "隐藏作废 1" }));
  expect(chosen(await list())).toEqual([QUESTION]);
  expect(screen.getByTestId("location")).toBeEmptyDOMElement();
});

test.each(["?run=old", "?backtestId=old"])("a link to a withdrawn run (%s) opens it, marked", async (search) => {
  open([old, strategy], search);
  expect(chosen(await list())).toEqual(["v8.9 融合"]);
  expect(screen.getByRole("note")).toHaveTextContent("作废");
});

test("a link to a run that no longer exists says so instead of showing another as if it were asked for", async () => {
  open([strategy], "?run=bt_gone");
  await list();
  expect(screen.getByText(`链接指定的回测 bt_gone 不存在。下面是 ${QUESTION}。`)).toBeInTheDocument();
});

test("when every run is withdrawn, the page has no result to show", async () => {
  open([old]);
  expect(await screen.findByText("没有可用的回测")).toBeInTheDocument();
  expect(screen.getByText(/现有 1 个回测全部作废/)).toBeInTheDocument();
  expect(screen.queryByLabelText("决策指标")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "显示作废 1" }));
  expect(chosen(await list())).toEqual(["v8.9 融合"]);
  expect(screen.getByRole("note")).toHaveTextContent("作废");
});

test("the verdict leads: its words, the interval against 0 and the goal, and the rules it missed", async () => {
  open([control, { ...strategy, preregistration: { ...strategy.preregistration!, measure: "每日对数收益之差的平均，乘以 252", criteria: [
    { id: "years", label: "至少 4 年跑赢对照", passed: true, measured: "跑赢的年份 4" }, { id: "dsr", label: "DSR 不低于 0.95", passed: null, measured: null }, ...strategy.preregistration!.criteria] } }]);
  const verdict = await screen.findByRole("region", { name: "结论" });
  await waitFor(() => expect(within(verdict).getByRole("figure")).toHaveAccessibleName("比等权组合每年多 +2.26 个百分点，95% 区间 −6.90 到 +10.63"));
  expect(within(verdict).getByRole("figure")).not.toHaveTextContent("目标");
  expect(verdict).toHaveTextContent("目标里“每年多 10 个百分点”这一项，按两个年化收益之差判断，不看这个数。");
  expect(verdict).toHaveTextContent(`未通过，无法判定${QUESTION}比等权对照每年 +2.26 个百分点，95% 区间 −6.90 到 +10.63。区间包含 0：数据无法判定有没有超额，不等于证明了没有。`);
  expect(within(verdict).getAllByRole("listitem").map((item) => item.textContent)).toEqual([
    "没达到超额下限高于 0+2.26 个百分点，95% 区间 −6.90 到 +10.63", "未评估DSR 不低于 0.95", "达到至少 4 年跑赢对照跑赢的年份 4"]);
  // Above the tiles, and the excess is the first of them.
  const strip = screen.getByLabelText("决策指标");
  expect(verdict.compareDocumentPosition(strip) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(within(strip).getAllByRole("article")[0]).toHaveTextContent("比等权对照每年多（百分点）+2.26对照 14.54%，裁决以它为准");
  expect(within(strip).getAllByRole("article")[0]).toHaveAttribute("data-lead", "true");
  expect(screen.getByRole("region", { name: "口径" })).toHaveTextContent(`要回答的问题${QUESTION}E1 runtime/reports/e1/verdict.json`); // codes are for the audit
  expect(screen.getByRole("region", { name: "口径" })).toHaveTextContent("参考基准，不用于裁决全部股票等权年化 12.00%。含当天买不到的股票");
});

test("the basis says what the data could not know, and how large a comparison book was on a signal day", async () => {
  const gap = "沪市和北交所全程没有 ST 证据；46% 的买入金额落在状态未知的股票上";
  open([{ ...control, namesHeld: null, namesPerSignal: { fewest: 3571, most: 5417, average: 4649 }, trustClass: "research_certified_panel_st_incomplete", trustNote: gap, tradeCount: null }]);
  const basis = await screen.findByRole("region", { name: "口径" });
  expect(basis).toHaveTextContent("持仓数每个信号日的名单平均 4,649 只，最少 3,571，最多 5,417");
  expect(basis).toHaveTextContent(`认证面板，ST 证据不全${gap}。`);
  expect(screen.getByText("日均换手", { selector: ".iw-metric *" }).closest(".iw-metric")).toHaveTextContent("买卖合计占净值，按工作日平均（含节假日）");
});

test("the chart compares with the control that decides", async () => {
  const fetchMock = open([control, strategy]);
  expect(await screen.findByRole("img", { name: "组合与等权对照的净值、累计差距和回撤" })).toBeInTheDocument();
  expect(fetchMock.mock.calls.map(([url]) => String(url))).toContainEqual(expect.stringContaining("/backtests/control/equity"));
});

test("a cost the run did not record is not a zero", async () => {
  open([backtest("bare", { totalCost: null, totalCostBasis: null, slippageCost: null, turnover: null, benchmark: null })]);
  await list();
  const metric = (label: string) => screen.getByText(label, { selector: ".iw-metric *" }).closest(".iw-metric");
  expect(metric("总成本（元）")).toHaveTextContent("未记录");
  expect(metric("日均换手")).toHaveTextContent("未记录");
  expect(screen.getByRole("region", { name: "口径" })).toHaveTextContent("没有记录成本");
});

test("orders list what could not be filled, count every outcome, and filter by code", async () => {
  const fetchMock = open([strategy]);
  const orders = await screen.findByRole("region", { name: "委托与成交" });
  expect(await within(orders).findByRole("row", { name: /贵州茅台 600519\.SH .* 买入 拒绝：现金不足 1,078\.50 100 未记录 —/ })).toBeInTheDocument();
  expect(orders).toHaveTextContent("成交 3,270，拒绝（现金不足） 12");
  fireEvent.click(within(orders).getByRole("button", { name: "下一页" }));
  fireEvent.change(await within(orders).findByLabelText("证券代码"), { target: { value: "000001.sz" } });
  fireEvent.click(within(orders).getByRole("button", { name: "筛选" }));
  await waitFor(() => {
    const last = new URL(String(fetchMock.mock.calls.filter(([url]) => String(url).includes("/trades")).at(-1)?.[0]), "http://x");
    expect([last.searchParams.get("symbol"), last.searchParams.get("page")]).toEqual(["000001.SZ", "1"]);
  });
});

test("an unreadable catalogue is an error, not an empty one", async () => {
  open(null);
  expect(await screen.findByText("读不到回测")).toBeInTheDocument();
  expect(screen.queryByText("还没有回测")).toBeNull();
});

test("a run judged on the yearly difference itself is not said to leave the goal to something else; sixteen conditions are counted", async () => {
  const fetched = open([control, { ...strategy, preregistration: { ...strategy.preregistration!, measure: null, criteria: [
    { id: "growth_10_above", label: "增长多 10", passed: false, measured: "差" }, { id: "years", label: "至少 4 年跑赢对照", passed: true, measured: "4" }] } }]);
  const verdict = await screen.findByRole("region", { name: "结论" });
  expect(verdict).toHaveTextContent("达到目标要满足 2 项条件：达到 1 项，没有达到 1 项。");
  await waitFor(() => expect(fetched.mock.results.length).toBeGreaterThan(1));
  await act(() => new Promise((done) => setTimeout(done, 400)));          // the register has answered: the goal is known to the page
  expect(verdict).not.toHaveTextContent("不看这个数");
});

test.each([
  ["not computed yet", null, "股价调整的更正还没有算，这个结论先不要单独引用。"],
  ["unreadable", { state: "unreadable" }, "股价调整更正的记录读不了，这个结论不能单独引用。"],
])("the verdict of the hybrid is not quoted alone where the correction is %s", async (_name, priceSteps, said) => {
  open([control, { ...strategy, preregistration: { ...strategy.preregistration!, experiment: "ALPHA_C37" } }], "", undefined, { state: "published", priceSteps });
  expect(await within(await screen.findByRole("region", { name: "结论" })).findByText(said)).toBeInTheDocument();
});
