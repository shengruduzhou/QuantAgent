import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, test, vi } from "vitest";
import type { PaperAccount, PaperPreview, PaperSubmission } from "../../api/paperAccount";
import { paperAccount } from "../../test/paperAccount";
import type { PaperExecutionEvidence } from "./ExecutionEvidence";
import { PaperAccountPage } from "./PaperAccountPage";
import { evidenceDue, evidenceLine } from "./accountState";
import type { VenueRule } from "./venueRules";

const RULES: VenueRule[] = [
  { id: "max_drawdown", label: "回撤熔断", description: "", threshold: 0.2, unit: "fraction" },
  { id: "max_order_notional", label: "单笔金额", description: "", threshold: 200_000, unit: "cny" },
  { id: "max_daily_loss", label: "当日亏损", description: "", threshold: 0.05, unit: "fraction" },
  { id: "max_daily_turnover", label: "当日换手", description: "", threshold: 2, unit: "fraction" },
  { id: "max_single_name_weight", label: "一只股票占净值", description: "", threshold: 0.1, unit: "fraction" },
];
const NEVER_RUN = { journal: { state: "unavailable", path: "runtime/paper/execution_journal.jsonl", recordCount: 0, unresolvedCount: 0 } };

function evidence(overrides: { [Key in keyof PaperExecutionEvidence]?: Partial<PaperExecutionEvidence[Key]> } = {}): PaperExecutionEvidence {
  return {
    journal: { state: "valid", path: "runtime/paper/execution_journal.jsonl", recordCount: 2, unresolvedCount: 0, ...overrides.journal },
    accountIdentity: { state: "valid", ...overrides.accountIdentity },
    canonicalPrefix: { state: "valid", boundTerminalCount: 1, legacyBoundTerminalCount: 0, legacyUnboundTerminalCount: 0, ...overrides.canonicalPrefix },
    summary: { attention: "ok", latestStatus: "execution_observed", latestSignalDate: "2026-08-07", latestExecutionDate: "2026-08-10", sessionClosed: true, orderCount: 1, fillCount: 1, navBefore: 1_000_000, navAfter: 1_001_200, ...overrides.summary },
    records: [{ sequence: 2, signalDate: "2026-08-07", executionDate: "2026-08-10", status: "execution_observed", recordedAt: "2026-08-10T07:01:00+00:00", recordSha256: "1234" }],
    operatorTruth: { paperExecutionEvidence: true, accountIdentityVerified: true, canonicalExecutionPrefixCertified: true, productionLiveCertified: false, authoritativeCalendarCertified: false, ...overrides.operatorTruth },
  };
}

function open(account: PaperAccount | null, execution: unknown = NEVER_RUN, submissions: PaperSubmission[] = [], preview?: PaperPreview, refusal?: string | number | Error): ReturnType<typeof vi.fn> {
  const fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method === "POST" && refusal instanceof Error) throw refusal;
    if (init?.method === "POST" && refusal) return new Response(JSON.stringify({ detail: refusal }), { status: typeof refusal === "number" ? refusal : 422 });
    const data = init?.method === "POST" ? { status: "queued" }
      : url.includes("/paper/account") ? account : url.includes("/risk/rules") ? RULES : url.includes("/paper/submissions") ? submissions
        : url.includes("/paper/orders/preview") ? preview : url.includes("/market/day") ? { tracked: { stocks: 3640, without: ["科创板", "北交所"] } } : execution;
    return new Response(data === null ? "boom" : JSON.stringify({ status: "ready", data, issues: [] }), { status: data === null ? 503 : 200 });
  });
  vi.stubGlobal("fetch", fetch);
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><PaperAccountPage /></MemoryRouter></QueryClientProvider>);
  return fetch;
}

const orders = (): HTMLElement => screen.getByRole("region", { name: "现在能不能下单" });
const limit = async (name: RegExp): Promise<HTMLElement> => within(await screen.findByRole("table", { name: "纸面账户限额" })).getByRole("row", { name });
const metric = (label: string): HTMLElement => screen.getByText(label, { selector: ".iw-metric *" }).closest(".iw-metric") as HTMLElement;

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("the account", () => {
  test("shows net value, limits and holdings, with nothing to handle when nothing blocks it", async () => {
    open(paperAccount());
    expect(await screen.findByText("纸面熔断：未触发")).toBeInTheDocument();
    expect(screen.getByText("实盘已禁用")).toBeInTheDocument();
    expect(orders()).toHaveTextContent(/^现在提交的委托算 2026-10-09 的：能成交的话，按当天收盘价成交。结果在 2026-10-12 中午前后（北京时间）能看到。前提是你手工采了收盘快照。/);
    await waitFor(() => expect(screen.getByRole("region", { name: "下一笔纸面委托" })).toHaveTextContent("能下单的股票有 3,639 只，其中 7 只在 2026-09-30 没有成交。还不能下单：科创板、北交所。"));
    expect(orders()).not.toHaveAttribute("data-rail");
    expect(await limit(/^当日亏损/)).toHaveTextContent("5%1.96%已用 39%2026-09-30");
    expect(await limit(/^一只股票占净值/)).toHaveTextContent("10%30.60%已用 306%贵州茅台，2026-09-30 收盘"); // from the holdings, no check needed
    const holding = screen.getByRole("row", { name: /贵州茅台 600519\.SH · 食品饮料/ });
    expect(holding).toHaveTextContent("1,530.00 没有新价格，按最后收盘价（2026-09-29）306,000.00+6,000.0030.6%"); // suspended on the last day
    expect(within(holding).getByText("+6,000.00")).toHaveAttribute("data-market", "up");
    const limits = await screen.findByRole("table", { name: "纸面账户限额" });
    expect(within(limits).getByRole("row", { name: /回撤熔断 .*在限额内 20% 4\.76% 已用 24% 2026-09-30 收盘/ })).toBeInTheDocument();
    expect(within(limits).getByRole("row", { name: /单笔金额 .*逐笔检查 200,000 元 —/ })).toBeInTheDocument();
  });

  test("an account that cannot go on says which day and which stocks stop it, and what to run", async () => {
    const { progress } = paperAccount();
    open(paperAccount({ progress: { ...progress, blocked: { session: "2026-10-09", symbols: ["000001.SZ", "600519.SH"], unread: ["000001.SZ"] }, delistingNoticesError: "no such file", workerError: "OSError: disk full", calendarError: "交易日历不可读：OSError", nextSession: null } }));
    const said = await screen.findByRole("region", { name: "现在能不能下单" });
    expect(said).toHaveTextContent("账户停在 2026-10-09 之前：查不到 贵州茅台（600519.SH） 那天有没有除权除息");
    expect(said).toHaveTextContent("平安银行（000001.SZ） 那天除权除息，还没有读过它的分红页面");
    expect(said).toHaveTextContent("读不到公司的退市整理期公告");
    const commands = [...said.querySelectorAll("code")].map((each) => each.textContent?.replace(/\d{4}-\d\d-\d\d/g, "<day>")); // whole lines, to be copied as they are
    const table = (what: string): string => `u0_pit_intervals.py ${what} --allow-network --max-minutes 300 --out-dir runtime/data/u0/pit_<day>`;
    // Both tables in one line: copied one by one around midnight, two commands would make two folders.
    expect(commands).toEqual(["u0_pit_intervals.py dividends --held --allow-network", "u0_eod_snapshot.py capture --allow-network", `${table("factors")} && venv/bin/python3 scripts/${table("dividends")}`, "u0_pit_intervals.py calendar --allow-network"]
      .map((what) => `cd /srv/quant && venv/bin/python3 scripts/${what}`));
    expect(said).toHaveTextContent("处理委托时出错：OSError: disk full");
    expect(said).toHaveTextContent("不能下单：交易日历不可读：OSError");
    expect(said).not.toHaveTextContent("现在提交的委托");
    expect(said).toHaveAttribute("data-rail", "warning");
  });

  test("a holding that left the market says what becomes of it", async () => {
    const { holdings, progress } = paperAccount();
    open(paperAccount({
      holdings: [{ ...holdings[0], name: "东兴证券", delisted: "2026-09-29" }, { ...holdings[1], name: "萃华退", delisted: "2026-09-30", writeOffDue: true }],
    }));
    const said = await screen.findByRole("region", { name: "持仓" });
    expect(said).toHaveTextContent("东兴证券（000001.SZ） 已于 2026-09-29 退市，没有退市整理期的公告。");
    expect(said).toHaveTextContent("它不影响其他委托，你在这里没有要做的事。");
    expect(said).toHaveTextContent("萃华退（600519.SH） 已于 2026-09-30 退市，下一个交易日按 0 核销。");
    cleanup();
    open(paperAccount({ holdings: [{ ...holdings[0], delisted: "2026-09-29" }], progress: { ...progress, delistingNoticesError: "no such file" } }));
    expect(await screen.findByRole("region", { name: "持仓" })).not.toHaveTextContent("没有退市整理期的公告"); // nobody could read them
  });

  test("what changed the account without an order is listed with its cash, its shares and its basis", async () => {
    const row = { name: null, session: "2026-07-15", shares: 1_000, cash: 0, newShares: 0, delistedOn: null, close: null };
    open(paperAccount({ holdings: [], corporateActions: [
      { ...row, symbol: "000004.SZ", name: "国华退", basis: "delisting_writeoff", delistedOn: "2026-07-14", close: 0.51 },
      { ...row, symbol: "001210.SZ", basis: "corporate_action", cash: 250, newShares: 400 },
      { ...row, symbol: "600519.SH", basis: "corporate_action", cash: 27_000 },
      { ...row, symbol: "000972.SZ", basis: "factor_value_equivalent", cash: 95.24 }] }));
    const said = await screen.findByRole("region", { name: "除权除息与核销" });
    const [, ...rows] = within(said).getAllByRole("row").map((each) => each.textContent);
    expect(rows).toEqual([
      "国华退 000004.SZ2026-07-15按 0 核销 1,000 股 2026-07-14 退市，按最后收盘价值 510.00 元",
      "001210.SZ 001210.SZ2026-07-15新股 400 股 除权前持有 1,000 股+250.00",
      "600519.SH 600519.SH2026-07-15分红 除权前持有 1,000 股+27,000.00",
      "000972.SZ 000972.SZ2026-07-15按价值记账 没有对得上的分红送转记录，价格的变动折成现金，不扣红利税+95.24",
    ]);
    expect(said).toHaveTextContent("已实现盈亏包含税前的分红");
  });

  test("the figures say what they leave out", async () => {
    open(paperAccount({ latentDividendTax: 480 }));
    await screen.findByText("纸面熔断：未触发");
    expect(metric("净值（元）")).toHaveTextContent("没有扣除全部卖出时要交的红利税 480.00");
    expect(metric("现金（元）")).toHaveTextContent("累计另付费用 12.50；累计滑点 87.50，已经算在成交价里");
    expect(metric("净值（元）")).toHaveTextContent("按 2026-09-30 的收盘价估值，其中 306,000.00 元按更早的收盘价");
    cleanup();
    open(paperAccount({}, { nav: 1_004_450 }));
    await screen.findByText("纸面熔断：未触发");
    expect(metric("开户以来的盈亏（元）")).toHaveTextContent("+4,450.00+0.45%，截至 2026-09-30 收盘。已实现 −1,250.00，浮动 +5,700.00");
  });

  test("a tripped switch leads with its reason, its time and how to clear it", async () => {
    open(paperAccount({}, {
      drawdownFromPeak: 0.231,
      killSwitch: { active: true, scope: "PORTFOLIO", reason: "drawdown 23.10% exceeds 20.00%", triggeredAt: "2026-09-30T06:58:12+00:00", reduceOnly: true, switches: [] },
    }));
    expect(await screen.findByText("纸面熔断：已触发（整个账户）")).toBeInTheDocument();
    const blockers = orders();
    expect(blockers).toHaveAttribute("data-rail", "danger");
    expect(blockers).toHaveTextContent("drawdown 23.10% exceeds 20.00%，2026-09-30 14:58（北京时间） 触发");
    expect(blockers).toHaveTextContent("只能减仓：买入被拒，卖出放行");
    expect(blockers.querySelector("code")).toHaveTextContent("cd /srv/quant && venv/bin/python3 -m quantagent.cli paper-clear-kill-switch --ledger runtime/paper_orders/operational.jsonl --confirm --author \"你的名字\" --reason \"理由\"");
    expect(blockers.querySelector("li")).toHaveTextContent("熔断已触发");
  });

  test("a daily-loss halt is a one-session stop, not the kill switch", async () => {
    open(paperAccount({}, { dailyLossHalt: { active: true, session: "2026-09-30", limitCny: 51_000 } }));
    expect(await screen.findByText("纸面熔断：未触发")).toBeInTheDocument();
    expect(orders()).toHaveTextContent("2026-09-30 的亏损超过上限，那天停止了买入。只影响那一天，下一个交易日照常。");
  });

  test("without a risk engine every reading is unmeasured, never 0 or standing by", async () => {
    open(paperAccount({}, {
      riskEngineAttached: false, limits: null, peakEquity: null, drawdownFromPeak: null, sessionTurnover: null, sessionStartEquity: null, industryLimit: null, lastPortfolioCheck: null,
      reasons: { riskEngine: "no_risk_engine_attached: no portfolio limit is applied" },
    }));
    expect(await screen.findByText("纸面熔断：没有接入")).toBeInTheDocument();
    expect(screen.queryByText(/未触发/)).toBeNull();
    for (const label of [/^回撤熔断/, /^当日亏损/, /^当日换手/]) {
      expect(await limit(label)).toHaveTextContent("没有执行风险引擎没有接入");
      expect((await limit(label)).textContent?.match(/%/g)).toHaveLength(1); // the limit itself
    }
    const limits = await screen.findByRole("table", { name: "纸面账户限额" });
    expect(within(limits).getAllByText("没有执行")).toHaveLength(RULES.length);
  });

  test("an unpriced holding and a missing identity say what is unknown and why", async () => {
    const reason = "no_identity_record: this HTTP paper account has no immutable identity file";
    open(paperAccount(
      { accountIdentity: { portfolioId: "paper_api", initialCash: 1_000_000, accountInstanceId: null, identitySha256: null, identityPath: "x.json", reasons: { accountInstanceId: reason } } },
      { nav: null, drawdownFromPeak: null, unpriceableSymbols: ["600519.SH"], lastPortfolioCheck: null, reasons: { nav: "unpriceable_positions: 600519.SH", drawdownFromPeak: "nav_unavailable", lastPortfolioCheck: "no_portfolio_check_run_in_this_process" } },
    ));
    expect(await screen.findByRole("region", { name: "现在能不能下单" })).toHaveTextContent("无法估值：贵州茅台（600519.SH） 没有行情。");
    expect(metric("净值（元）")).toHaveTextContent("未测量");
    const facts = screen.getByRole("complementary", { name: "账户证据" });
    expect(facts).toHaveTextContent("未记录没有账户身份文件");
    expect(facts).toHaveTextContent("启动服务时设定");
    expect(facts).toHaveTextContent("没有运行过");
  });

  test("the account and a failed check have names; the codes of the account come after them", async () => {
    open(paperAccount({}, { lastPortfolioCheck: { verdict: "REJECTED", approved: false, failed_checks: ["concentration:600519.SH", "drawdown", "a_check_added_later"], decided_at: "2026-09-30T07:00:00Z", checks: [] } }));
    const facts = await screen.findByRole("complementary", { name: "账户证据" });
    expect(facts).toHaveTextContent("账户网页下单用的模拟账户初始资金");
    expect(facts).toHaveTextContent("未过项一只股票占净值 600519.SH、回撤、a_check_added_later");
    expect(facts).toHaveTextContent("2026-09-30 15:00（北京时间）");
  });

  test("no industry map explains why every buy is refused", async () => {
    open(paperAccount({}, { industryLimit: { limit: 0.3, mode: "refuse_unmeasured", mapLoaded: false, mapSymbolCount: 0, source: null, error: null } }));
    expect(await screen.findByRole("region", { name: "现在能不能下单" })).toHaveTextContent("买入全部被拒：没有行业归属表");
  });

  test("an unreadable account is unknown, not clear", async () => {
    open(null);
    expect(await screen.findByRole("alert")).toHaveTextContent("不能当作没有触发");
    expect(screen.getByText("纸面熔断：未知")).toBeInTheDocument();
    expect(screen.getByText("实盘状态未知")).toBeInTheDocument();
    expect(screen.queryByText(/未触发/)).toBeNull();
  });
});

describe("an order", () => {
  const PREVIEW: PaperPreview = {
    symbol: "600519.SH", name: "贵州茅台", side: "BUY", quantity: 100, limitPrice: null, session: "2026-10-09", sendable: true, refusals: [], industry: "食品饮料",
    last: { close: 1_530, date: "2026-09-30", snapshot: false }, announced: null, held: 0, sellable: 0,
    most: null,
    estimate: { price: 1_531.224, notional: 153_122.4, quantity: 100, cash: -153_200, cashAfter: 246_800, others: 0, cashAfterAll: 246_800, costs: { slippage: 122.4, commission: 38.28, stampDuty: 0, transferFee: 1.53, impact: 5, dividendTax: 0 } },
  };
  const FILLED: PaperSubmission = {
    idempotencyKey: "a", runId: "web", enteredAt: "2026-09-29T12:00:00+00:00", symbol: "000001.SZ", name: "平安银行", side: "BUY", quantity: 5_000, limitPrice: 11.2, session: "2026-09-30",
    state: "partly_filled", filledQuantity: 3_000, why: { code: "volume_cap", text: "超过当天成交量的 10%" }, cancellable: false, sessionOver: false, awaitsSnapshot: false, resultOn: null, expected: [],
    fill: { price: 11, notional: 33_000, cash: -33_005.33, costs: { slippage: 26.4, commission: 5, stampDuty: 0, transferFee: 0.33, impact: 0, dividendTax: 0 } },
  };
  const WAITING: PaperSubmission = { ...FILLED, idempotencyKey: "b", state: "waiting", filledQuantity: 0, session: "2026-10-09", why: null, cancellable: true, resultOn: "2026-10-12", fill: null };
  const form = (): HTMLElement => screen.getByRole("region", { name: "下一笔纸面委托" });
  const posts = (fetch: ReturnType<typeof vi.fn>): Array<[string, Record<string, unknown>]> =>
    fetch.mock.calls.filter(([, init]) => init?.method === "POST").map(([url, init]) => [new URL(String(url)).pathname, JSON.parse(String(init.body))]);
  const type = (label: string, text: string): void => {
    fireEvent.change(within(form()).getByLabelText(label), { target: { value: text } });
    fireEvent.blur(within(form()).getByLabelText(label));
  };
  const fill = async (): Promise<void> => {
    await screen.findByRole("region", { name: "下一笔纸面委托" });
    type("证券代码或名称", "600519.sh");
    fireEvent.click(within(form()).getByRole("button", { name: "查询" }));
    type("股数", "100");
  };

  test("shows its price, its costs by kind and its day before it can be sent, and is sent for that day", async () => {
    const fetch = open(paperAccount(), NEVER_RUN, [], PREVIEW);
    await screen.findByRole("region", { name: "下一笔纸面委托" });
    expect(within(form()).getByRole("button", { name: "提交买入委托" })).toBeDisabled();
    await fill();
    await waitFor(() => expect(form()).toHaveTextContent("另付的费用44.81 元从现金里扣：佣金 38.28、过户费 1.53、冲击成本 5.00"));
    for (const text of ["委托日期2026-10-09", "估计成交价1,531.224 元已含滑点，其中滑点整笔合计 122.40 元，不再另扣", "最近的收盘价1,530.00 元2026-09-30 的日行情，估计和检查都按它", "估计成交金额153,122.40 元", "成交后的现金246,800.00 元"]) expect(form()).toHaveTextContent(text);
    fireEvent.click(within(form()).getByRole("button", { name: "提交买入委托" }));
    await waitFor(() => expect(form()).toHaveTextContent("已提交：买入 100 股 贵州茅台（600519.SH），委托日期 2026-10-09。"));
    expect(document.activeElement).toHaveTextContent("已提交：买入 100 股 贵州茅台");
    const [[path, sent]] = posts(fetch);
    expect(path).toBe("/api/paper/orders");
    expect(sent).toMatchObject({ symbol: "600519.SH", side: "BUY", quantity: 100, limitPrice: null, tradeDate: "2026-10-09", runId: "web", signalId: `web-${String(sent.idempotencyKey)}` });
    expect(within(form()).getByLabelText("股数")).toHaveValue("");
  });

  test("the close it is estimated by stands with its day and its source, and every sentence means that day", async () => {
    open(paperAccount(), NEVER_RUN, [], {
      ...PREVIEW, quantity: 5_000, last: { close: 1_538.5, date: "2026-10-08", snapshot: true }, announced: { cash: 0.25, newShares: 0.4 }, refusals: [{ code: "cash_available", text: "现金不够" }] });
    await fill();
    await waitFor(() => expect(form()).toHaveTextContent("最近的收盘价1,538.50 元2026-10-08 的收盘快照，估计和检查都按它"));
    for (const text of ["按 2026-10-08 的成交量，只能成交 100 股", "这里的估计和检查仍按 2026-10-08 的收盘价。", "按 2026-10-08 的收盘价估计，这笔委托会被拒绝：现金不够。",
      "估计用最近的收盘价：日行情还没有那一天时，取当晚的收盘快照。成交、估值和委托当天的检查只按日行情。"]) expect(form()).toHaveTextContent(text);
  });

  test("sent again after a lost answer it is the same order; changed, it is another", async () => {
    const fetch = open(paperAccount(), NEVER_RUN, [], PREVIEW, "calendar_unreadable: 交易日历读不出来");
    await fill();
    const button = (): HTMLElement => within(form()).getByRole("button", { name: /^提交/ });
    await waitFor(() => expect(button()).toBeEnabled());
    fireEvent.click(button());
    expect(await within(form()).findByRole("alert")).toHaveTextContent("交易日历读不出来");
    fireEvent.click(button());
    await waitFor(() => expect(posts(fetch)).toHaveLength(2));
    type("限价（元）", "1540");
    await waitFor(() => expect(button()).toBeEnabled());
    fireEvent.click(button());
    await waitFor(() => expect(posts(fetch)).toHaveLength(3));
    const keys = posts(fetch).map(([, body]) => body.idempotencyKey);
    expect(keys[1]).toBe(keys[0]);
    expect(keys[2]).not.toBe(keys[0]);
    expect(posts(fetch)[2][1].limitPrice).toBe(1540);
  });

  test("what no price can change blocks it, what the last close would refuse only warns", async () => {
    open(paperAccount(), NEVER_RUN, [], { ...PREVIEW, sendable: false, refusals: [{ code: "invalid_lot", text: "股数不合规" }], estimate: null });
    await fill();
    await waitFor(() => expect(form()).toHaveTextContent("不能提交：股数不合规。"));
    expect(within(form()).getByRole("button", { name: "提交买入委托" })).toBeDisabled();
    cleanup();
    open(paperAccount(), NEVER_RUN, [], { ...PREVIEW, refusals: [{ code: "cash_available", text: "现金不够" }], most: 300 });
    await fill();
    await waitFor(() => expect(form()).toHaveTextContent("成交后的现金246,800.00 元按 2026-09-30 的收盘价估计，这笔委托会被拒绝：现金不够。最多能买 300 股。仍然提交（预计会被拒绝）")); // the figures before the verdict, the verdict before the button
    expect(within(form()).queryByRole("button", { name: "提交买入委托" })).toBeNull();
    const anyway = within(form()).getByRole("button", { name: "仍然提交（预计会被拒绝）" });
    expect(anyway).toBeEnabled();
    expect(anyway).not.toHaveAttribute("data-variant");
    expect(form()).toHaveTextContent("估计成交价");
    expect(form()).not.toHaveTextContent("除权除息，公告");
    cleanup();
    open(paperAccount(), NEVER_RUN, [], { ...PREVIEW, announced: { cash: 0.25, newShares: 0.4 } });
    await fill();
    await waitFor(() => expect(form()).toHaveTextContent("那天除权除息，公告为每股现金 0.250 元、送转 0.400 股，参考价会变，限价可能因此被拒绝。"));
  });

  test("a waiting order can be cancelled; a finished one shows price, costs, cash and reason", async () => {
    const fetch = open(paperAccount(), NEVER_RUN, [WAITING, FILLED]);
    const [, waiting] = within(await screen.findByRole("table", { name: "等待中的委托" })).getAllByRole("row");
    const [, filled] = within(screen.getByRole("table", { name: "已结束的委托" })).getAllByRole("row");
    expect(filled).toHaveTextContent("平安银行 000001.SZ · 2026-09-29 20:00买入 5,000 股 限价 11.202026-09-30部分成交3,000 股，每股 11.000 元，已含滑点；其中滑点整笔合计 26.40 元另付费用 5.33：佣金 5.00、过户费 0.33超过当天成交量的 10%−33,005.33");
    expect(within(filled).queryByRole("button")).toBeNull();
    fireEvent.click(within(waiting).getByRole("button", { name: "撤回：买入 5,000 股 平安银行（000001.SZ），委托日期 2026-10-09" }));
    await waitFor(() => expect(posts(fetch)).toEqual([["/api/paper/orders/b/cancel", { idempotencyKey: "b", runId: "web" }]]));
    await waitFor(() => expect(screen.getByText("已撤回：买入 5,000 股 平安银行（000001.SZ），委托日期 2026-10-09。")).toHaveFocus());
  });

  test("Enter in a number takes it over and never sends; the button sends one order for two clicks", async () => {
    const fetch = open(paperAccount(), NEVER_RUN, [], PREVIEW);
    await fill();
    const send = within(form()).getByRole("button", { name: "提交买入委托" });
    await waitFor(() => expect(send).toBeEnabled());
    for (const label of ["股数", "限价（元）"]) {
      const field = within(form()).getByLabelText(label);
      fireEvent.keyDown(field, { key: "Enter" });
      expect(field.closest("form")).toBeNull(); // a browser sends the form around a field on Enter
    }
    expect(send).toHaveAttribute("type", "button");
    await waitFor(() => expect(send).toBeEnabled());
    expect(posts(fetch)).toEqual([]);
    fireEvent.click(send);
    fireEvent.click(send);
    await screen.findByText(/^已提交：/);
    expect(posts(fetch)).toHaveLength(1);
  });

  test.each([["限价（元）", "43,x", "限价要填大于 0 的数字。委托没有提交。"], ["限价（元）", "43,5", "限价要填大于 0 的数字。委托没有提交。"], ["限价（元）", "0", "限价要填大于 0 的数字。委托没有提交。"],
    ["股数", "1.5", "股数要填大于 0 的整数。委托没有提交。"], ["股数", "-100", "股数要填大于 0 的整数。委托没有提交。"]])("%s %s stays in its field with a message, and nothing can be sent", async (label, text, message) => {
    const fetch = open(paperAccount(), NEVER_RUN, [], PREVIEW);
    await fill();
    await waitFor(() => expect(within(form()).getByRole("button", { name: "提交买入委托" })).toBeEnabled());
    const field = within(form()).getByLabelText(label);
    fireEvent.change(field, { target: { value: text } });
    expect(within(form()).getByRole("button", { name: "提交买入委托" })).toBeDisabled(); // before any pause
    fireEvent.keyDown(field, { key: "Enter" });
    expect(field).toHaveValue(text);
    expect(field).toHaveAttribute("aria-invalid", "true");
    expect(field).toHaveAccessibleDescription(message);
    fireEvent.click(within(form()).getByRole("button", { name: "提交买入委托" }));
    expect(posts(fetch)).toEqual([]);
    type(label, "1,000");
    await waitFor(() => expect(within(form()).getByRole("button", { name: "提交买入委托" })).toBeEnabled());
    expect(field).not.toHaveAttribute("aria-invalid");
  });

  test("the preview follows typing without leaving the field, and another name above belongs to no order", async () => {
    open(paperAccount(), NEVER_RUN, [], PREVIEW);
    await fill();
    await waitFor(() => expect(form()).toHaveTextContent("估计成交价"));
    fireEvent.change(within(form()).getByLabelText("股数"), { target: { value: "200" } });
    expect(form()).not.toHaveTextContent("估计成交价");
    await waitFor(() => expect(form()).toHaveTextContent("估计成交价"));
    expect(within(form()).getAllByRole("status").map((each) => each.textContent)).toContain("估计好了：成交价 1,531.224 元，另付费用 44.81 元，成交后的现金 246,800.00 元。");
    type("证券代码或名称", "平安银行");
    expect(within(form()).getByRole("button", { name: "提交买入委托" })).toBeDisabled();
  });

  /** The list of orders is not answered either: nobody can know. */
  const silent = (fetch: ReturnType<typeof vi.fn>, day = "2026-10-09"): void => {
    const answer = fetch.getMockImplementation() as typeof globalThis.fetch;
    fetch.mockImplementation(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (String(url).includes("/paper/submissions")) throw new TypeError("Failed to fetch");
      return String(url).includes("/paper/orders/preview") ? new Response(JSON.stringify({ status: "ready", data: { ...PREVIEW, session: day }, issues: [] })) : answer(url, init);
    });
  };

  test.each([["no answer", new TypeError("Failed to fetch")], ["an answer from something in between", 502]])("after %s it says what is not known, keeps saying so, and what is typed again goes out as the same order", async (_name, failure) => {
    const fetch = open(paperAccount(), NEVER_RUN, [], PREVIEW, failure);
    await fill();
    const send = within(form()).getByRole("button", { name: "提交买入委托" });
    await waitFor(() => expect(send).toBeEnabled());
    silent(fetch, "2026-10-12"); // from now on the estimate is for the day after
    fireEvent.click(send);
    const said = await within(form()).findByRole("alert");
    expect(said).toHaveTextContent("没有收到服务的回答，不知道收到了这笔委托没有：买入 100 股 贵州茅台（600519.SH），委托日期 2026-10-09。再提交这一笔也不会重复下单。");
    await waitFor(() => expect(said).toHaveFocus());
    expect(form()).not.toHaveTextContent("Failed to fetch");
    type("股数", "1000");
    type("股数", "100");
    expect(within(form()).getByRole("alert")).toHaveTextContent("不知道收到了这笔委托没有"); // two changes, and still there
    await waitFor(() => expect(form()).toHaveTextContent("委托日期2026-10-12"));
    await waitFor(() => expect(send).toBeEnabled());
    fireEvent.click(send);
    await waitFor(() => expect(posts(fetch)).toHaveLength(2));
    await waitFor(() => expect(send).toBeEnabled());
    type("股数", "300");
    fireEvent.click(within(within(form()).getByRole("alert")).getByRole("button", { name: "再提交这一笔" }));
    await waitFor(() => expect(posts(fetch)).toHaveLength(3));
    for (const each of posts(fetch)) expect(each).toEqual(posts(fetch)[0]); // key and day included: a newer day under the same key is a conflict
    await waitFor(() => expect(send).toBeEnabled());
    fireEvent.click(send); // another order, and the first is not forgotten over it
    await waitFor(() => expect(within(form()).getAllByRole("alert")).toHaveLength(2));
    expect(posts(fetch)[3][1]).toMatchObject({ quantity: 300, tradeDate: "2026-10-12" });
    expect(posts(fetch)[3][1].idempotencyKey).not.toBe(posts(fetch)[0][1].idempotencyKey);
  });

  test("changed and changed back while the answer is still out, it is the same order when the answer never comes", async () => {
    const fetch = open(paperAccount(), NEVER_RUN, [], PREVIEW);
    await fill();
    const send = within(form()).getByRole("button", { name: "提交买入委托" });
    await waitFor(() => expect(send).toBeEnabled());
    silent(fetch);
    const answer = fetch.getMockImplementation() as typeof globalThis.fetch;
    let lose = (): void => undefined;
    fetch.mockImplementation(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "POST") await new Promise<void>((_, reject) => { lose = () => reject(new TypeError("Failed to fetch")); });
      return answer(url, init);
    });
    fireEvent.click(send);
    await waitFor(() => expect(posts(fetch)).toHaveLength(1));
    type("股数", "1000");
    type("股数", "100");
    lose();
    await within(form()).findByRole("alert");
    await waitFor(() => expect(send).toBeEnabled());
    fireEvent.click(send);
    await waitFor(() => expect(posts(fetch)).toHaveLength(2));
    expect(posts(fetch)[1]).toEqual(posts(fetch)[0]);
  });

  test("a list read since that does not show the order says so, and the same order is sent again", async () => {
    const fetch = open(paperAccount(), NEVER_RUN, [], PREVIEW, new TypeError("Failed to fetch"));
    await fill();
    const send = within(form()).getByRole("button", { name: "提交买入委托" });
    await waitFor(() => expect(send).toBeEnabled());
    fireEvent.click(send);
    await waitFor(() => expect(within(form()).getByRole("alert")).toHaveTextContent("服务没有回答，等待中的委托里也没有这一笔：买入 100 股 贵州茅台（600519.SH），委托日期 2026-10-09。再提交这一笔不会重复下单。"));
    fireEvent.click(send);
    await waitFor(() => expect(posts(fetch)).toHaveLength(2));
    expect(posts(fetch)[1]).toEqual(posts(fetch)[0]);
    type("限价（元）", "1540");
    await waitFor(() => expect(within(form()).queryByRole("alert")).toBeNull());
  });

  test("an order typed while the last one is under way is not wiped by its answer", async () => {
    const fetch = open(paperAccount(), NEVER_RUN, [], PREVIEW);
    await fill();
    const send = within(form()).getByRole("button", { name: "提交买入委托" });
    await waitFor(() => expect(send).toBeEnabled());
    const answer = fetch.getMockImplementation() as typeof globalThis.fetch;
    let release = (): void => undefined;
    fetch.mockImplementation(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "POST") await new Promise<void>((done) => { release = done; });
      return answer(url, init);
    });
    fireEvent.click(send);
    await waitFor(() => expect(posts(fetch)).toHaveLength(1));
    type("股数", "200");
    release();
    await screen.findByText(/^已提交：买入 100 股/);
    expect(within(form()).getByLabelText("股数")).toHaveValue("200");
  });

  test("a second order just like one that waits is called that, on its button too", async () => {
    const same = { ...WAITING, symbol: "600519.SH", name: "贵州茅台", quantity: 100, limitPrice: null };
    open(paperAccount(), NEVER_RUN, [{ ...same, idempotencyKey: "x", side: "SELL" }, { ...same, idempotencyKey: "y", session: "2026-10-08" }, { ...same, idempotencyKey: "z", state: "cancelled" }], PREVIEW);
    await fill();
    await waitFor(() => expect(within(form()).getByRole("button", { name: "提交买入委托" })).toBeEnabled());
    cleanup();
    const fetch = open(paperAccount(), NEVER_RUN, [same], PREVIEW);
    await fill();
    const again = await within(form()).findByRole("button", { name: "再提交一笔同样的委托" });
    expect(form()).toHaveTextContent("已经有一笔同样的委托在等待。再提交就是第二笔，两笔都会执行。再提交一笔同样的委托");
    expect(within(form()).getAllByRole("status")[1]).toHaveTextContent("已经有一笔同样的委托在等待。");
    expect(again).not.toHaveAttribute("data-variant");
    fireEvent.click(again);
    await waitFor(() => expect(posts(fetch)).toHaveLength(1));
    expect(posts(fetch)[0][1].idempotencyKey).not.toBe("b");
  });

  test("the cash counts the other waiting orders, and an order cannot be sent while another process writes", async () => {
    open(paperAccount(), NEVER_RUN, [], { ...PREVIEW, estimate: { ...PREVIEW.estimate!, others: 2, cashAfterAll: 1_200 } });
    await fill();
    await waitFor(() => expect(form()).toHaveTextContent("成交后的现金246,800.00 元等待中的另外 2 笔也成交的话，剩 1,200.00 元"));
    cleanup();
    open(paperAccount({ writable: false }), NEVER_RUN, [], { ...PREVIEW, estimate: { ...PREVIEW.estimate!, others: 1, cashAfterAll: -300 } });
    await fill();
    await waitFor(() => expect(form()).toHaveTextContent("等待中的另外 1 笔也成交的话，现金不够，差 300.00 元"));
    expect(within(form()).getByRole("button", { name: "提交买入委托" })).toBeDisabled();
  });

  test("an order whose answer was lost is recognised in the list", async () => {
    const rows: PaperSubmission[] = [];
    const fetch = open(paperAccount(), NEVER_RUN, rows, PREVIEW, new TypeError("Failed to fetch"));
    await fill();
    const send = within(form()).getByRole("button", { name: "提交买入委托" });
    await waitFor(() => expect(send).toBeEnabled());
    const answer = fetch.getMockImplementation() as typeof globalThis.fetch;
    fetch.mockImplementation(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "POST") rows.push({ ...WAITING, idempotencyKey: JSON.parse(String(init.body)).idempotencyKey });
      return answer(url, init);
    });
    fireEvent.click(send);
    expect(await screen.findByText(/^已提交：买入 100 股 贵州茅台（600519.SH），委托日期 2026-10-09。/)).toBeInTheDocument();
    expect(within(form()).queryByRole("alert")).toBeNull();
    expect(within(form()).getByLabelText("股数")).toHaveValue(""); // there is nothing left to send again
  });

  test("an order that will probably be refused is not reported as a success", async () => {
    const rows: PaperSubmission[] = [];
    const fetch = open(paperAccount(), NEVER_RUN, rows, PREVIEW, new TypeError("Failed to fetch"));
    await fill();
    const send = within(form()).getByRole("button", { name: "提交买入委托" });
    await waitFor(() => expect(send).toBeEnabled());
    const answer = fetch.getMockImplementation() as typeof globalThis.fetch;
    fetch.mockImplementation(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "POST") rows.push({ ...WAITING, idempotencyKey: JSON.parse(String(init.body)).idempotencyKey, expected: [{ code: "cash_available", text: "现金不够" }] });
      return answer(url, init);
    });
    fireEvent.click(send);
    const notice = await screen.findByText(/^已提交：买入 100 股 贵州茅台（600519.SH），委托日期 2026-10-09。.*按最近的收盘价会被拒绝：现金不够。$/);
    expect(notice).toHaveAttribute("data-tone", "warning");
  });

  test("a limit away from the market says on which side the price is, also beside what refuses the order", async () => {
    const short = { code: "limit_not_reached", text: "估计成交价 1,531.224 元高于限价 1,500 元，按这个价不会成交" };
    const rows: PaperSubmission[] = [];
    const fetch = open(paperAccount(), NEVER_RUN, rows, { ...PREVIEW, limitPrice: 1_500, refusals: [short] });
    await fill();
    type("限价（元）", "1500");
    await waitFor(() => expect(form().querySelector(".paper-notice")).toHaveTextContent(/^估计成交价 1,531.224 元高于限价 1,500 元，按这个价不会成交。当天仍然这样就不成交。$/));
    expect(within(form()).getAllByRole("status").map((each) => each.textContent).join()).toMatch(/成交后的现金 246,800.00 元。估计成交价 1,531.224 元高于限价 1,500 元，按这个价不会成交。/);
    const send = within(form()).getByRole("button", { name: "提交买入委托" }); // it waits for its price, which is no refusal
    expect(send).toHaveAttribute("data-variant", "primary");
    const answer = fetch.getMockImplementation() as typeof globalThis.fetch;
    fetch.mockImplementation(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (init?.method === "POST") rows.push({ ...WAITING, idempotencyKey: JSON.parse(String(init.body)).idempotencyKey, expected: [short] });
      return answer(url, init);
    });
    fireEvent.click(send);
    const notice = await screen.findByText(/^已提交：.*可以撤回。估计成交价 1,531.224 元高于限价 1,500 元，按这个价不会成交。$/);
    expect(notice).toHaveAttribute("data-tone", "success");
    cleanup();
    open(paperAccount(), NEVER_RUN, [{ ...WAITING, expected: [short] }, { ...WAITING, idempotencyKey: "z", expected: [{ code: "cash_available", text: "现金不够" }, short] }],
      { ...PREVIEW, limitPrice: 1_500, refusals: [{ code: "cash_available", text: "现金不够" }, short], most: 300 });
    const [, alone, both] = within(await screen.findByRole("table", { name: "等待中的委托" })).getAllByRole("row");
    expect(alone).toHaveTextContent("等待成交撤回估计成交价 1,531.224 元高于限价 1,500 元，按这个价不会成交。结果在");
    expect(within(alone).getByText("等待成交")).not.toHaveAttribute("data-tone");
    expect(both).toHaveTextContent("按最近的收盘价会被拒绝：现金不够");
    expect(within(both).getAllByRole("listitem").map(({ textContent }) => textContent)).toEqual(["现金不够", short.text]); // each on its own line
    expect(within(both).getByText("等待成交")).toHaveAttribute("data-tone", "warning");
    await fill();
    await waitFor(() => expect(form()).toHaveTextContent("这笔委托会被拒绝：现金不够估计成交价 1,531.224 元高于限价 1,500 元，按这个价不会成交最多能买 300 股。仍然提交（预计会被拒绝）"));
    expect(within(form().querySelector<HTMLElement>(".paper-notice") as HTMLElement).getAllByRole("listitem")).toHaveLength(2);
  });

  test("a waiting order names what stands against it, and what is over can no longer be cancelled", async () => {
    const against = { ...WAITING, idempotencyKey: "c", expected: [{ code: "cash_available", text: "现金不够" }] };
    open(paperAccount(), NEVER_RUN, [against, { ...WAITING, idempotencyKey: "d", cancellable: false }, { ...WAITING, idempotencyKey: "e", expected: null }]);
    const [, refused, auction, unknown] = within(await screen.findByRole("table", { name: "等待中的委托" })).getAllByRole("row");
    expect(refused).toHaveTextContent("按最近的收盘价会被拒绝：现金不够。");
    expect(unknown).toHaveTextContent("要用的数据现在读不出来，不知道会不会被拒绝。");
    expect(refused).toHaveTextContent("结果在 2026-10-12 中午前后（北京时间）能看到。");
    expect(auction).toHaveTextContent("收盘集合竞价已经开始，不能再撤回。结果在 2026-10-12 中午前后（北京时间）能看到。");
    expect([refused, auction, unknown].map((row) => within(row).queryAllByRole("button").length)).toEqual([1, 0, 1]);
  });

  test.each([
    ["2026-09-30T15:01:00+08:00", "当天行情到达后入账，一般在 2026-10-01 中午（北京时间 12 点，日本时间 13 点左右）。"],
    ["2026-10-01T23:59:00+08:00", "当天行情到达后入账，一般在 2026-10-01 中午（北京时间 12 点，日本时间 13 点左右）。"], // still the day itself
    ["2026-10-02T00:01:00+08:00", "本该在 2026-10-01 中午入账，还没有：当天的行情没有到，或者账户停在更早的一天。"], // a day that has passed is no promise
  ])("an order whose session is over says when it is booked, and is late only from the day after on: %s", async (now, text) => {
    vi.useFakeTimers({ toFake: ["Date"], now: new Date(now) });
    try {
      open(paperAccount(), NEVER_RUN, [{ ...WAITING, cancellable: false, sessionOver: true, session: "2026-09-30", resultOn: "2026-10-01" }]);
      const row = await screen.findByRole("row", { name: /等待入账/ });
      expect(row).toHaveTextContent(`等待入账2026-09-30 已收盘，不能再撤回。${text}`);
      expect(within(row).queryByRole("button")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  test("the promised day says what it hangs on while no schedule takes the closing snapshots, before anything is held too", async () => {
    // "Result on 12-29 around noon": without a snapshot that somebody takes on the evening of 12-28 the account does not get there.
    const needs = { ...WAITING, awaitsSnapshot: true };
    open(paperAccount(), NEVER_RUN, [needs, { ...WAITING, idempotencyKey: "c", quantity: 700 }]);
    await screen.findByText("纸面熔断：未触发");
    const commands = (): Array<string | null> => [...orders().querySelectorAll("code")].map((each) => each.textContent);
    const both = ["u0_eod_snapshot.py capture --allow-network", "u0_pit_intervals.py dividends --held --allow-network"].map((script) => `cd /srv/quant && venv/bin/python3 scripts/${script}`);
    expect(orders()).toHaveTextContent("每个交易日北京时间 16:20 到 24 点（日本时间 17:20 到次日 1 点）要先后运行下面两条命令，下一次是 2026-10-09。漏了一天不能补采：账户停在前一个交易日");
    expect(commands()).toEqual(both);
    expect(orders().querySelector("details")).toBeNull(); // in sight, not behind a press
    expect(await screen.findByRole("row", { name: /买入 5,000 股.*等待成交/ })).toHaveTextContent("结果在 2026-10-12 中午前后（北京时间）能看到。前提是 2026-10-09 的收盘快照当晚手工采好了。");
    expect(screen.getByRole("row", { name: /买入 700 股.*等待成交/ })).not.toHaveTextContent("前提是"); // it is there already, or this session needs none
    const held = screen.getByRole("region", { name: "持仓" });
    expect(held).toHaveTextContent("下次快照 2026-10-09，要手工采。");
    expect(within(held).getByRole("link", { name: "看要运行的命令" })).toHaveAttribute("href", "/#by-hand");
    expect(orders().querySelector("#by-hand")).not.toBeNull();
    cleanup();

    const { progress } = paperAccount();
    open(paperAccount({ holdings: [], positions: {}, progress: { ...progress, evidence: null } }), NEVER_RUN, [WAITING]);
    await screen.findByText("纸面熔断：未触发");
    expect(orders()).toHaveTextContent("买入成交以后，要靠你手工采收盘快照。从成交后的下一个交易日起");
    expect(commands()).toEqual(both);
    cleanup();

    open(paperAccount({ progress: { ...progress, snapshotByHand: false } }), NEVER_RUN, [needs]);
    await screen.findByText("纸面熔断：未触发");
    expect(orders().textContent).toBe("现在提交的委托算 2026-10-09 的：能成交的话，按当天收盘价成交。结果在 2026-10-12 中午前后（北京时间）能看到。");
    expect(await screen.findByRole("region", { name: "持仓" })).toHaveTextContent("现在没有要做的。收盘快照采到 2026-09-30。每个交易日自动采，下一次是 2026-10-09。");
    expect(document.body).not.toHaveTextContent("手工");
  });

  test("a purchase that still waits for late prices asks for the snapshot of tonight like a holding", async () => {
    const { progress } = paperAccount();
    const evidence = { ...progress.evidence!, session: "2026-10-12", unbooked: "2026-10-09", booked: false, snapshot: false, exDatesKnown: false, today: true, nextSnapshot: "2026-10-12" };
    const bought = paperAccount({ holdings: [], positions: {}, progress: { ...progress, closedSession: null, evidence, waiting: 1 } });
    open(bought, NEVER_RUN, [{ ...WAITING, sessionOver: true }]);
    await screen.findByText("纸面熔断：未触发");
    expect(orders().querySelector("#by-hand")).toHaveTextContent("需要处理：今晚要手工采收盘快照。2026-10-09 的买入还没有入账，先当作已经成交。持有股票时，每个交易日北京时间 16:20 到 24 点（日本时间 17:20 到次日 1 点）要先后运行下面两条命令，下一次是 2026-10-12。");
    expect(evidenceLine(bought)).toContain("2026-10-09 的买入还没有入账，先当作已经成交。收盘快照采到 2026-09-30。");
    const missed = paperAccount({ progress: { ...bought.progress, evidence: { ...evidence, today: false } } });
    expect([evidenceDue(missed), evidenceLine(missed)]).toEqual([{ words: "漏了 2026-10-12 的收盘快照", tone: "danger" }, expect.stringContaining("2026-10-12 的错过了，纸面账户过不了这一天。")]);
  });

  test("the finished orders come twenty at a time", async () => {
    open(paperAccount(), NEVER_RUN, Array.from({ length: 23 }, (_, index) => ({ ...FILLED, idempotencyKey: `n${index}` })));
    const table = await screen.findByRole("table", { name: "已结束的委托" });
    expect(within(table).getAllByRole("row")).toHaveLength(21);
    fireEvent.click(screen.getByRole("button", { name: "再显示 3 笔，还有 3 笔" }));
    expect(within(table).getAllByRole("row")).toHaveLength(24);
  });

  test.each([
    [{ snapshot: false, today: true, exDatesKnown: false, lastSnapshot: "2026-09-29" }, "需要处理：今晚要手工采收盘快照。", "2026-09-30 的还没有采北京时间 24 点（日本时间次日 1 点）之前还能采。错过了，账户就停在前一个交易日，直到"],
    [{ snapshot: false, exDatesKnown: false }, "需要处理：漏了 2026-09-30 的收盘快照。", "2026-09-30 的错过了不能补采。账户过不了这一天"],
    [{ exDatesKnown: false, unread: ["600519.SH"] }, "需要处理：还要读分红页面。", "还没有读：贵州茅台（600519.SH）它们那天除权除息。读过之前，账户停在 2026-09-30。"],
    [{}, "下次快照 2026-10-09，要手工采。", "2026-09-30 的已保存分红检查2026-09-30 的已完成，没有要读的"],
  ])("the holdings say first what has to be done, and what the last session still needs", async (part, first, text) => {
    const { progress } = paperAccount();
    open(paperAccount({ progress: { ...progress, evidence: { ...progress.evidence!, booked: false, ...part } } }));
    const said = await screen.findByRole("region", { name: "持仓" });
    expect(said).toHaveTextContent(first);
    expect(said).toHaveTextContent(text);
    expect(said.querySelector("code")).toBeNull(); // the commands stand once, beside the promised day
    cleanup();
    open(paperAccount({ progress: { ...progress, snapshotByHand: false, evidence: { ...progress.evidence!, booked: false, ...part } } }));
    const scheduled = await screen.findByRole("region", { name: "持仓" });
    expect(scheduled.querySelector("details")?.open).toBe(first.startsWith("需要处理")); // in sight when they are needed
    expect(scheduled.querySelector("code")).toHaveTextContent("cd /srv/quant && venv/bin/python3 scripts/u0_eod_snapshot.py capture --allow-network");
  });
});

describe("the continuous loop's journal", () => {
  const panel = (): HTMLElement => screen.getByRole("region", { name: "连续纸面循环" });

  test("a loop that never ran says so in one line", async () => {
    open(paperAccount());
    expect(await screen.findByText(/从未运行，没有执行记录/)).toBeInTheDocument();
    expect(within(panel()).queryByText("执行证据")).toBeNull();
  });

  test("an observed session is evidence, and still not live certification", async () => {
    open(paperAccount(), evidence());
    expect(await within(await screen.findByRole("region", { name: "连续纸面循环" })).findByRole("status")).toHaveTextContent("已执行");
    expect(within(panel()).getByText("执行证据").closest("div")).toHaveTextContent("是");
    expect(within(panel()).getByText("实盘风控已认证").closest("div")).toHaveTextContent("否");
    expect(within(panel()).getByRole("row", { name: /^2026-08-10 已执行 .* 2026-08-10 15:01/ })).toBeInTheDocument();
  });

  test("an unresolved attempt outranks a newer success", async () => {
    open(paperAccount(), evidence({ journal: { unresolvedCount: 1 }, summary: { attention: "critical" } }));
    expect(await screen.findByRole("alert")).toHaveTextContent("有 1 次执行开始后没有结束，不能把最近一次成功当作账户正常");
  });

  test.each([
    ["an invalid journal", evidence({ journal: { state: "invalid", reason: "hash-chain verification failed" }, summary: { latestStatus: null } }), "执行记录校验失败：hash-chain verification failed"],
    ["an invalid identity", evidence({ accountIdentity: { state: "invalid", reason: "digest mismatch" } }), "账户身份校验失败：digest mismatch"],
    ["an indeterminate outcome", evidence({ summary: { attention: "critical", latestStatus: "execution_indeterminate" } }), "结果不确定"],
  ])("%s is an alert", async (_name, value, text) => {
    open(paperAccount(), value);
    expect(await screen.findByRole("alert")).toHaveTextContent(text);
  });

  test("a frozen decision is pending, not executed", async () => {
    open(paperAccount(), evidence({ summary: { attention: "pending", latestStatus: "daily_decision_frozen", latestDecisionKind: "target" }, operatorTruth: { paperExecutionEvidence: false } }));
    expect(await screen.findByText("当日决策已冻结，等待执行")).toHaveAttribute("role", "status");
    expect(within(panel()).getByText("执行证据").closest("div")).toHaveTextContent("否");
    cleanup();
    open(paperAccount(), evidence({ summary: { latestStatus: "daily_decision_frozen", latestDecisionKind: "no_target" } }));
    expect(await screen.findByText("当日决策是不交易，已冻结。")).toBeInTheDocument();
  });
});
