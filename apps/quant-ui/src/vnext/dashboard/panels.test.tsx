import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { farBelow } from "../../test/farBelow";
import { healthyPipeline, operationsHealth } from "../../test/operationsHealth";
import { paperAccount } from "../../test/paperAccount";
import { REGISTER } from "../../test/register";
import { Feedback } from "../shell/Feedback";
import { Machine, PaperCard, RecentRuns, Schedule } from "./Cards";
import { GoalInterval } from "./GoalInterval";
import { KpiRow } from "./KpiRow";
import { moved, readLayout, type PanelPlace } from "./layout";
import { MarketToday } from "./MarketToday";
import { OpenDecisions } from "./OwnerPanels";
import { PipelineHealthPanel } from "./PipelineHealthPanel";
import { VNextDashboard } from "./VNextDashboard";

vi.mock("../../components/EChart", () => ({ EChart: ({ ariaLabel }: { ariaLabel: string }) => <div role="img" aria-label={ariaLabel} /> }));
beforeEach(() => localStorage.clear());
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function show(page: ReactNode, routes: Record<string, unknown> = {}, at = "/"): ReturnType<typeof vi.fn> {
  const fetch = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const path = Object.keys(routes).find((route) => String(input).includes(route));
    const data = path ? routes[path] : String(input).includes("/paper/account") ? paperAccount() : [];
    return new Response(JSON.stringify({ status: "ready", data, issues: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetch);
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter initialEntries={[at]}>{page}</MemoryRouter></QueryClientProvider>);
  return fetch;
}

const session = { date: "2026-12-18", stocks: 3, up: 1, down: 2, flat: 0, limitUp: 0, limitDown: 0, median: -0.01, valueTraded: 1e12 };
const DAY = {
  date: "2026-12-21", sessions: [session, { ...session, date: "2026-12-21", up: 2, down: 1, limitUp: null, limitDown: 1, median: 0.0123, valueTraded: 1.1e12 }],
  industries: { rows: [{ name: "银行", label: "银行", stocks: 2, up: 1, median: -0.02, valueTraded: 1e9 }, { name: "综合", label: "综合", stocks: 1, up: 0, median: null, valueTraded: null }], unclassified: 0, asOf: "2025-08-29" },
  mostTraded: [{ symbol: "600519.SH", name: "贵州茅台", close: 1500, change: 0.015, valueTraded: 5e9 }], sourcePath: "runtime/panel.parquet",
  tracked: { date: "2026-12-21", sessionsBehind: 0, pricesOn: "2026-12-22", stocks: 3, without: ["科创板", "2020-09-25 以后上市的股票"] }, wholeMarket: null,
};
const WHOLE = { ...session, date: "2026-12-21", stocks: 5573, up: 2943, down: 2383, median: 0.0015, valueTraded: 1.2e12, valueTradedBefore: 1.6e12, sourcePath: "runtime/eod/daily_bars.parquet" };

test("the market panel says what was measured and calls the rest unknown", async () => {
  show(<MarketToday />, { "/market/day": DAY });
  const panel = await screen.findByRole("region", { name: "市场" });
  await waitFor(() => expect(panel).toHaveTextContent("涨停 / 跌停未知 / 1"));
  expect(panel).toHaveTextContent("涨跌幅中位数+1.23%");
  expect(panel).toHaveTextContent("比前一日 +10.0%");
  expect(within(panel).getByRole("heading", { level: 3 })).toHaveTextContent("本机跟踪的 3 只：没有科创板、2020-09-25 以后上市的股票");
  expect(panel).toHaveTextContent("没有可用的全市场收盘快照，下面的数字不代表全市场");
  expect(within(panel).getByRole("heading", { name: "行业涨跌幅中位数，点开看股票" })).toBeInTheDocument(); // of the tracked stocks, so it does not say 全市场
  expect(within(panel).getByRole("list", { name: "各行业涨跌幅中位数" })).toHaveTextContent("银行−2.00%1/2 上涨综合—0/1 上涨");
  expect(within(panel).getByRole("link", { name: "贵州茅台" })).toHaveAttribute("href", "/stock-replay?symbol=600519.SH");
});

test("the headline is the whole market's where the day has a snapshot, and each part says whom it describes", async () => {
  show(<MarketToday />, { "/market/day": { ...DAY, wholeMarket: WHOLE } });
  const panel = await screen.findByRole("region", { name: "市场" });
  await waitFor(() => expect(within(panel).getAllByRole("heading", { level: 3 }).map((title) => title.textContent)).toEqual(["全市场 5,573 只", "本机跟踪的 3 只：没有科创板、2020-09-25 以后上市的股票"]));
  expect(within(panel).getByRole("heading", { name: "全市场各行业的涨跌幅中位数，点开看股票" })).toBeInTheDocument();
  expect(panel).not.toHaveTextContent("补进来"); // the tracked stocks are of the same day
  expect(panel.querySelectorAll(".ops-figures")).toHaveLength(1);
  expect(panel).toHaveTextContent("上涨 / 下跌2,943 / 2,383");
  expect(panel).toHaveTextContent("比前一日 −25.0%");
  expect(panel).toHaveTextContent("runtime/eod/daily_bars.parquet");
  expect(panel).toHaveTextContent("行业按截至 2025-08-29 的申万一级分类");
});

test.each([
  [1, "2099-12-23", "到 2026-12-21。2026-12-22 的行情在 2099-12-23 中午补进来。"],
  [1, "2026-12-23", "到 2026-12-21。2026-12-22 的行情本该在 2026-12-23 中午补进来，还没有；原因见每日流水线。"], // a day that has passed is no promise
  [3, "2099-12-23", "到 2026-12-21，缺最近 3 个交易日。平时只缺最近一个；原因见每日流水线。"], // nor is there one for a habit that broke
  [null, "2099-12-23", "到 2026-12-21。本机的交易日历不含 2026-12-22，不知道缺几个交易日。"],
])("the newest closing snapshot leads, and the tracked stocks say how far they reach: %s behind, due %s", async (sessionsBehind, pricesOn, said) => {
  show(<MarketToday />, { "/market/day": { ...DAY, date: "2026-12-22", tracked: { ...DAY.tracked, sessionsBehind, pricesOn }, wholeMarket: { ...WHOLE, date: "2026-12-22" }, industries: { ...DAY.industries, unclassified: 2 } } });
  const panel = await screen.findByRole("region", { name: "市场" });
  await waitFor(() => expect(within(panel).getByRole("heading", { level: 2 }).parentElement).toHaveTextContent("市场2026-12-22"));
  expect(within(panel).getByText(said)).toBeInTheDocument();
  expect(panel).toHaveTextContent("另有 2 只不在这份分类里，行业未知。");
});

test.each([
  ["2026-12-23T15:59:00Z", "到 2026-12-21。2026-12-22 的行情在 2026-12-23 中午补进来。"], // 23:59 in Beijing: still the day itself
  ["2026-12-23T16:01:00Z", "到 2026-12-21。2026-12-22 的行情本该在 2026-12-23 中午补进来，还没有；原因见每日流水线。"],
])("prices are late only when the day they were due on is over in Beijing: at %s", async (now, said) => {
  vi.useFakeTimers({ toFake: ["Date"], now: new Date(now) });
  try {
    show(<MarketToday />, { "/market/day": { ...DAY, date: "2026-12-22", tracked: { ...DAY.tracked, sessionsBehind: 1, pricesOn: "2026-12-23" } } });
    expect(await screen.findByText(said)).toBeInTheDocument();
  } finally {
    vi.useRealTimers();
  }
});

test("the turnover of the whole market is not compared with a day that has no snapshot", async () => {
  show(<MarketToday />, { "/market/day": { ...DAY, wholeMarket: { ...WHOLE, valueTradedBefore: null } } });
  const panel = await screen.findByRole("region", { name: "市场" });
  await waitFor(() => expect(panel).toHaveTextContent("全市场 5,573 只"));
  expect(panel).not.toHaveTextContent("比前一日");
});

test("an industry opens its stocks, and closes again", async () => {
  show(<MarketToday />, { "/market/industries/": [{ symbol: "600000.SH", name: "浦发银行", close: 8.1, change: -0.02, valueTraded: null }], "/market/day": DAY });
  const tile = await screen.findByRole("button", { name: /银行/ });
  expect(tile).toHaveAttribute("aria-expanded", "false");
  fireEvent.click(tile);
  expect(await screen.findByRole("table", { name: "银行的股票" })).toHaveTextContent("浦发银行 600000.SH8.10−2.00%暂无");
  fireEvent.click(tile);
  expect(screen.queryByRole("table", { name: "银行的股票" })).toBeNull();
});

const InPane = ({ children }: { children: ReactNode }): JSX.Element => <main className="pane" style={{ overflowY: "auto" }}>{children}</main>;
const BANKS_WITH_TURNOVER = { "/market/industries/": [{ symbol: "600000.SH", name: "浦发银行", close: 8.1, change: -0.02, valueTraded: 5e8 }], "/market/day": DAY };
const BANKS = { "/market/industries/": [{ symbol: "600000.SH", name: "浦发银行", close: 8.1, change: -0.02, valueTraded: null }], "/market/day": DAY };

test("the stocks of a pressed industry come into view with the focus; closed, the focus is back on the tile", async () => {
  farBelow(["industry-stocks"]);
  show(<InPane><VNextDashboard /></InPane>, BANKS);
  fireEvent.click(await screen.findByRole("button", { name: /银行/ }));
  const stocks = await screen.findByRole("group", { name: "银行的股票" });
  await waitFor(() => expect(stocks).toHaveFocus());
  expect(document.querySelector(".pane")!.scrollTop).toBeGreaterThan(1_900);
  fireEvent.click(within(stocks).getByRole("button", { name: "收起" }));
  expect(screen.queryByRole("group", { name: "银行的股票" })).toBeNull();
  expect(screen.getByRole("button", { name: /银行/ })).toHaveFocus();
});

test("an industry that the address opens does not move the page", async () => {
  farBelow(["industry-stocks"]);
  show(<InPane><VNextDashboard /></InPane>, BANKS, "/?industry=银行");
  await screen.findByRole("table", { name: "银行的股票" });
  expect(document.querySelector(".pane")!.scrollTop).toBe(0);
  expect(document.body).toHaveFocus();
});

test("a link from a stock opens its industry: the first ten stocks, then all of them", async () => {
  const stocks = Array.from({ length: 12 }, (_, index) => ({ symbol: `6000${10 + index}.SH`, name: `第 ${index + 1} 只`, close: 8, change: 0.01, valueTraded: 1e8 }));
  show(<MarketToday />, { "/market/industries/": stocks, "/market/day": DAY }, "/?industry=银行#industries");
  const table = await screen.findByRole("table", { name: "银行的股票" });
  expect(document.getElementById("industries")).toHaveTextContent("涨跌幅中位数，点开看股票"); // the block the address names, or nothing scrolls there
  expect(within(table).getAllByRole("rowheader")).toHaveLength(10);
  fireEvent.click(screen.getByRole("button", { name: "显示全部 12 只" }));
  expect(within(table).getAllByRole("rowheader")).toHaveLength(12);
  fireEvent.click(screen.getByRole("button", { name: "收起" }));
  expect(screen.queryByRole("table", { name: "银行的股票" })).toBeNull();
});

const Address = (): JSX.Element => <output data-testid="address">{decodeURIComponent(useLocation().search)}</output>;

test("an industry that fell opens with its largest falls; an order once chosen stays for the next industry", async () => {
  // On a day of falls they were row 130 of 130, or 590 of 590.
  const changes: Array<[string, number | null]> = [["涨的", 0.02], ["跌的", -0.03], ["跌得最多的", -0.1], ["没有前收盘的", null]];
  const stocks = changes.map(([name, change], at) => ({ symbol: `60000${at}.SH`, name, close: 8, change, valueTraded: 1e8 }));
  show(<><MarketToday /><Address /></>, { "/market/industries/": stocks, "/market/day": DAY }, "/?industry=银行");
  const names = async (): Promise<(string | null)[]> => within(await screen.findByRole("table", { name: /^(银行|综合)的股票$/ })).getAllByRole("link").map(({ textContent }) => textContent);
  const [gains, falls] = [["涨的", "跌的", "跌得最多的", "没有前收盘的"], ["跌得最多的", "跌的", "涨的", "没有前收盘的"]];
  expect(await names()).toEqual(falls); // its median is −2%
  const pressed = (): (string | null)[] => within(screen.getByRole("navigation", { name: "排列顺序" })).getAllByRole("button", { pressed: true }).map(({ textContent }) => textContent);
  expect(pressed()).toEqual(["跌幅大的在前"]);
  fireEvent.click(screen.getByRole("button", { name: /^综合/ }));
  expect(await names()).toEqual(gains); // nothing says that this one fell
  fireEvent.click(screen.getByRole("button", { name: "涨幅大的在前" }));
  fireEvent.click(screen.getByRole("button", { name: /^银行/ }));
  expect(screen.getByTestId("address")).toHaveTextContent("?industry=银行&order=gain");
  expect(await names()).toEqual(gains);
  fireEvent.click(screen.getByRole("button", { name: "跌幅大的在前" }));
  fireEvent.click(screen.getByRole("button", { name: /^综合/ }));
  expect(screen.getByTestId("address")).toHaveTextContent("?industry=综合&order=fall");
  expect(await names()).toEqual(falls);
});

test("on a phone the turnover of a stock stands under its name, and not past the edge", async () => {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(330);
  show(<MarketToday />, BANKS_WITH_TURNOVER, "/?industry=银行");
  const table = await screen.findByRole("table", { name: "银行的股票" });
  await waitFor(() => expect(within(table).getAllByRole("columnheader").map(({ textContent }) => textContent)).toEqual(["股票", "收盘价", "涨跌幅"]));
  expect(within(table).getByRole("rowheader")).toHaveTextContent("浦发银行 600000.SH 成交额（元） 5.00亿");
});

test("no panel on the machine is said, not drawn as a quiet market", async () => {
  show(<MarketToday />, { "/market/day": null });
  expect(await screen.findByText("本机没有日行情面板，无法计算市场概况。")).toBeInTheDocument();
});

test("a job that did not start is an alarm with its last run, one that started is no success, and a dead one waits for the owner", async () => {
  const job = { id: "health_check", title: "健康检查", purpose: "", at: "17:30", state: "missed", lastRunAt: "2026-12-23T17:30+08:00", nextRunAt: "", tracePath: "runtime/x.log" };
  show(<Schedule />, { "/operations/schedule": [job, { ...job, id: "concepts", state: "ran" }, { ...job, id: "backfill", state: "useless", lastRunAt: null }] });
  const state = async (label: string): Promise<HTMLElement> => (await screen.findByText(label)).closest(".ops-state") as HTMLElement;
  expect(await state("没有运行")).toHaveAttribute("data-tone", "danger");
  expect(await state("没有运行")).toHaveTextContent("12-23 17:30");
  expect(await state("已运行")).toHaveAttribute("data-tone", "neutral");
  expect((await state("不产生数据")).textContent).toBe("不产生数据"); // no time of a next start that would do nothing
  expect(screen.getByRole("link", { name: "等你决定是否删除" })).toHaveAttribute("href", "/#decisions");
});

test("what nobody measured is unknown on the start page, never 0 and never an empty bar", async () => {
  const operations = { status: "failed" as const, health: operationsHealth(), retry: () => undefined };
  show(<><KpiRow operations={operations} show={vi.fn()} /><PaperCard /><Machine /></>, {
    "/paper/account": paperAccount({}, { nav: null, drawdownFromPeak: null, reasons: { nav: "unpriceable_positions", drawdownFromPeak: "nav_unavailable" } }),
    "/system/resources": { cpuPercent: null, memoryPercent: null, diskFreeBytes: null, diskTotalBytes: null, gpus: [] },
  });
  const paper = await screen.findByRole("region", { name: "纸面账户" });
  await waitFor(() => expect(paper).toHaveTextContent("净值（元）未测量持仓2 只回撤 / 上限未测量 / 20%"));
  const tiles = within(screen.getByRole("list", { name: "今天的六个数字" }));
  expect(tiles.getByRole("link", { name: /^纸面账户净值/ })).toHaveTextContent("纸面账户净值（元）未知持仓 2 只");
  expect(tiles.getByRole("link", { name: /^可用磁盘/ })).toHaveTextContent("可用磁盘未知没有读到显卡");
  const machine = await screen.findByRole("region", { name: "本机负载" });
  await waitFor(() => expect(machine).toHaveTextContent("处理器未知内存未知磁盘未知"));
  expect(within(machine).queryByRole("meter")).toBeNull();
});

test.each([
  [{}, "2026-12-22", "来自收盘快照；日线主表到 2026-12-21"],
  [{ through: "2026-12-21", snapshot: "2026-12-18", panelDueOn: null }, "2026-12-21", "落后 1 个交易日"],
  [{ through: null, panel: null, snapshot: null, panelDueOn: null }, "未知", "未知"],
])("the start page gives the day its prices reach, and says when the factors know less: %o", (part, day, note) => {
  const health = operationsHealth();
  show(<KpiRow operations={{ status: "failed", health: { ...health, prices: { ...health.prices, ...part } }, retry: () => undefined }} show={vi.fn()} />, {});
  expect(screen.getByRole("link", { name: /^行情截至/ }).textContent).toBe(`行情截至${day}${note}`);
});

test.each([
  [{ booked: false, snapshot: false, today: true, exDatesKnown: false, lastSnapshot: "2026-09-29" }, "今晚要手工采收盘快照", "warning"],
  [{ booked: false, snapshot: false, exDatesKnown: false, lastSnapshot: "2026-09-29" }, "漏了 2026-09-30 的收盘快照", "danger"],
  [{ booked: false, exDatesKnown: false, unread: ["600519.SH"] }, "还要读分红页面", "warning"],
  [{}, "下次快照 2026-10-09，要手工采", undefined],
])("what the held stocks need this evening stands first on the start page, and only then", async (part, words, tone) => {
  const operations = { status: "failed" as const, health: operationsHealth(), retry: () => undefined };
  const { progress } = paperAccount();
  show(<><KpiRow operations={operations} show={vi.fn()} /><PipelineHealthPanel view={operations} show={vi.fn()} /></>, { "/paper/account": paperAccount({ progress: { ...progress, evidence: { ...progress.evidence!, ...part } } }) });
  const note = await screen.findByText(`持仓 2 只；${words}`);
  expect(note.dataset.tone).toBe(tone);
  const todo = screen.getByRole("region", { name: /^每日流水线/ }).querySelector(".ops-todo") as HTMLElement;
  expect(todo.textContent?.startsWith(tone ? `纸面账户：${words}。` : "不用做什么。")).toBe(true);
  expect(within(todo).queryByRole("link", { name: "看要运行的命令" })?.getAttribute("href")).toBe(tone && "/paper#by-hand");
});

test("the card of the paper account says when to take the closing snapshot by hand, and what a missed one does", async () => {
  const { progress } = paperAccount();
  show(<PaperCard />, { "/paper/account": paperAccount() });
  const card = async (): Promise<HTMLElement> => { await screen.findByText("回撤 / 上限"); return screen.getByRole("region", { name: "纸面账户" }); };
  expect(await card()).toHaveTextContent("每个交易日都要手工采：下一次是 2026-10-09 北京时间 16:20 到 24 点（日本时间 17:20 到次日 1 点）。漏了一天，账户就停在前一个交易日。看要运行的命令");
  expect(screen.getByRole("link", { name: "看要运行的命令" })).toHaveAttribute("href", "/paper#by-hand");
  cleanup();
  show(<PaperCard />, { "/paper/account": paperAccount({ holdings: [], positions: {}, progress: { ...progress, evidence: null, waiting: 1 } }) });
  expect(await card()).toHaveTextContent("等待中的买入成交后，每个交易日北京时间 16:20 到 24 点（日本时间 17:20 到次日 1 点）都要手工采收盘快照。");
  cleanup();
  show(<PaperCard />, { "/paper/account": paperAccount({ holdings: [], positions: {}, progress: { ...progress, evidence: null, waiting: 0 } }) });
  expect(await card()).not.toHaveTextContent("快照"); // nothing is held and nothing will be
});

test("a measured load is a number and a bar", async () => {
  show(<Machine />, { "/system/resources": { cpuPercent: 0, memoryPercent: 93, diskFreeBytes: 0, diskTotalBytes: null, gpus: [] } });
  const meters = await screen.findAllByRole("meter");
  expect(meters.map((meter) => [meter.getAttribute("aria-label"), meter.getAttribute("aria-valuenow"), meter.dataset.tone])).toEqual([["处理器", "0", undefined], ["内存", "93", "warning"]]);
  expect(screen.getByRole("region", { name: "本机负载" })).toHaveTextContent("处理器0%内存93%磁盘剩 0");
});

const [asked] = REGISTER.decisions!.open;
test.each([
  ["2099-12-28", 3, "等你决定的有 3 件，最早一件最迟 2099-12-28 答复。"],
  ["2026-01-02", 2, "等你决定的有 2 件，最早一件的期限 2026-01-02 已经过了。"],
  [undefined, 1, "等你决定的有 1 件。"],
])("a pipeline that is not healthy says how many answers it waits for: first due %s", async (neededBy, count, said) => {
  const open = Array.from({ length: count }, (_, index) => ({ ...asked, id: `q${index}`, neededBy: index ? undefined : neededBy }));
  const bring = vi.fn();
  show(<PipelineHealthPanel view={{ status: "failed", health: operationsHealth(), retry: () => undefined }} show={bring} />, { "/register": { ...REGISTER, decisions: { open, answered: [] } } });
  const line = await screen.findByText((_, element) => element?.tagName === "P" && element.textContent?.startsWith(said) === true);
  fireEvent.click(within(line).getByRole("link", { name: "看要决定什么" }));
  expect(bring).toHaveBeenCalledWith("decisions"); // hidden, it comes back
});

test("a healthy pipeline asks for nothing", async () => {
  show(<><OpenDecisions /><PipelineHealthPanel view={{ status: "healthy", health: operationsHealth(healthyPipeline), retry: () => undefined }} show={vi.fn()} /></>, { "/register": REGISTER });
  await screen.findByText(asked.question); // the register has been read
  expect(screen.queryByText(/等你决定的有/)).toBeNull();
});

test("a withdrawn run is withdrawn on the start page too, although its job succeeded", async () => {
  const job = { id: "job_1", type: "strategy-pipeline", status: "succeeded", commandId: "run-full-real-training-v7", createdAt: "2026-06-01T00:00:00+00:00", outputPaths: [] };
  show(<RecentRuns />, { "/jobs": [{ ...job, runId: "run_1", standing: "withdrawn" }, { ...job, id: "job_2", commandId: "search-factor-fusion" }] });
  const row = async (name: string): Promise<HTMLElement> => (await screen.findByText(name)).closest("li") as HTMLElement;
  expect(await row("策略全流程")).toHaveTextContent("作废");
  expect(await row("策略全流程")).not.toHaveTextContent("完成");
  expect(await row("因子融合搜索")).toHaveTextContent("完成");
});

test("the goal chart reads as one sentence", () => {
  render(<GoalInterval excess={{ point: 2.26, low: -6.9, high: 10.63 }} />);
  const chart = screen.getByRole("figure", { name: "比等权组合每年多 +2.26 个百分点，95% 区间 −6.90 到 +10.63" });
  for (const label of ["−6.90", "+2.26", "+10.63", "0 与等权组合相同"]) expect(within(chart).getByText(label)).toBeInTheDocument();
  expect(chart).not.toHaveTextContent("目标");
});

const PLACES: PanelPlace[] = [{ id: "a", column: "main" }, { id: "b", column: "main" }, { id: "s", column: "side" }, { id: "c", column: "main" }];

test("a stored arrangement survives new, removed and damaged entries", () => {
  expect(readLayout(PLACES, null)).toEqual({ order: ["a", "b", "s", "c"], hidden: [] });
  expect(readLayout(PLACES, JSON.stringify({ order: ["c", "gone", "a", "a", 7], hidden: ["s", "gone"] }))).toEqual({ order: ["c", "a", "b", "s"], hidden: ["s"] });
  for (const damaged of ["{", "null", "[]", '{"order":5}']) expect(readLayout(PLACES, damaged).order).toHaveLength(4);
});

test("a panel moves within its column only", () => {
  const layout = readLayout(PLACES, null);
  expect(moved(layout, PLACES, "c", -1).order).toEqual(["a", "c", "s", "b"]);
  expect(moved(layout, PLACES, "s", 1)).toBe(layout);
  expect(moved(layout, PLACES, "a", -1)).toBe(layout);
});

test("a hidden panel stays hidden on the next visit and the pipeline cannot be hidden", async () => {
  show(<VNextDashboard />);
  fireEvent.click(screen.getByRole("button", { name: "排列面板" }));
  const choice = screen.getByRole("region", { name: "排列面板" });
  expect(within(choice).queryByText(/流水线/)).toBeNull();
  fireEvent.click(within(choice).getByRole("checkbox", { name: "本机负载" }));
  expect(screen.queryByRole("region", { name: "本机负载" })).toBeNull();
  expect(JSON.parse(localStorage.getItem("quantagent.dashboard.v1") ?? "{}").hidden).toEqual(["machine"]);
  fireEvent.click(within(choice).getByRole("button", { name: "恢复默认" }));
  expect(await screen.findByRole("region", { name: "本机负载" })).toBeInTheDocument();
});

test("feedback is sent with its page and language, and answers are shown", async () => {
  const note = { id: "1", createdAt: "2026-12-25T01:00:00+00:00", page: "/paper", kind: "wish", text: "显示行业分布", state: "done", answer: "已加上", answeredAt: null };
  const fetch = show(<Feedback page="/market-intelligence?view=heat" />, { "/feedback": [note] });
  fireEvent.click(screen.getByRole("button", { name: "写反馈" }));
  expect(await screen.findByText(/已加上/)).toBeInTheDocument();
  expect(screen.getByRole("dialog")).toHaveTextContent(/对“市场情报”的反馈.*已完成 · 写在“纸面账户” · 2026-12-25 09:00（北京时间）/); // pages by name, not by address
  expect(screen.getByRole("button", { name: "保存" })).toBeDisabled();
  fireEvent.change(screen.getByRole("textbox", { name: "内容" }), { target: { value: " 图太小 " } });
  fireEvent.click(screen.getByRole("button", { name: "保存" }));
  await screen.findByText("已保存。处理后在下面答复。");
  const post = fetch.mock.calls.find(([, init]) => (init as RequestInit)?.method === "POST");
  expect(JSON.parse(String((post?.[1] as RequestInit).body))).toMatchObject({ page: "/market-intelligence?view=heat", kind: "problem", text: "图太小", language: "zh" });
  fireEvent.keyDown(screen.getByRole("dialog"), { key: "Escape" });
  expect(screen.queryByRole("dialog")).toBeNull();
});

test("a comment nobody has dealt with can be taken back, an answered one cannot", async () => {
  const note = { id: "a1", createdAt: "2026-12-25T01:00:00+00:00", page: "/paper", kind: "wish", text: "写错了", state: "open", answer: null, answeredAt: null };
  const fetch = show(<Feedback page="/paper" />, { "/feedback": [note, { ...note, id: "a2", text: "显示行业分布", state: "done", answer: "已加上" }] });
  fireEvent.click(screen.getByRole("button", { name: "写反馈" }));
  fireEvent.click(await screen.findByRole("button", { name: "收回：写错了" }));
  expect(screen.queryByRole("button", { name: "收回：显示行业分布" })).toBeNull();
  await waitFor(() => expect(String(fetch.mock.calls.find(([, init]) => (init as RequestInit)?.method === "DELETE")?.[0])).toMatch(/\/feedback\/a1$/));
});

test("the feedback panel says what was done last: saved, taken back, saved again", async () => {
  // A remark that was gone again still stood under "Saved. The answer will appear below."
  const note = { id: "a1", createdAt: "2026-12-25T01:00:00+00:00", page: "/paper", kind: "wish", text: "写错了", state: "open", answer: null, answeredAt: null };
  show(<Feedback page="/paper" />, { "/feedback": [note] });
  fireEvent.click(screen.getByRole("button", { name: "写反馈" }));
  const field = screen.getByRole("textbox", { name: "内容" });
  const save = async (text: string): Promise<void> => {
    fireEvent.change(field, { target: { value: text } });
    expect(screen.queryByRole("status")).toBeNull(); // what is being written has not been saved
    fireEvent.click(screen.getByRole("button", { name: "保存" }));
    expect(await screen.findByRole("status")).toHaveTextContent(/^已保存。处理后在下面答复。$/);
  };
  await save("图太小");
  const back = screen.getByRole("button", { name: "收回：写错了" });
  back.focus();
  fireEvent.click(back);
  await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/^已收回。$/));
  expect(field).toHaveFocus();
  await save("字太小");
});

test("beside the excess, the start page says what the auditor expects from here on, where the register has it", async () => {
  const measured = { id: "M", kind: "edge", title: "混合模型", question: "问", status: "effective", result: "有效。", excess: { point: 12.83, low: 6.45, high: 19.47 }, comparison: "等权组合", registration: "x.md", backtestId: null };
  const operations = { status: "failed" as const, health: operationsHealth(), retry: () => undefined };
  for (const later of [{ low: 5, high: 7 }, undefined]) {
    show(<KpiRow operations={operations} show={vi.fn()} />, { "/register": { ...REGISTER, questions: [{ ...measured, later }] } });
    const tile = await screen.findByRole("link", { name: /^比等权多/ });
    await waitFor(() => expect(tile).toHaveTextContent("95% 区间 +6.45 至 +19.47。"));
    expect(tile.textContent?.endsWith("审计估计（不是检验）：以后更可能每年比对照多 5 至 7 个百分点。")).toBe(later !== undefined);
    cleanup();
  }
});
