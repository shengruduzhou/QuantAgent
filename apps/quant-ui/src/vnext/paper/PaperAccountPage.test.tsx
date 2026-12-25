import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, test, vi } from "vitest";
import type { PaperAccount } from "../../api/paperAccount";
import { paperAccount } from "../../test/paperAccount";
import type { PaperExecutionEvidence } from "./ExecutionEvidence";
import { PaperAccountPage } from "./PaperAccountPage";
import type { VenueRule } from "./venueRules";

const RULES: VenueRule[] = [
  { id: "max_drawdown", label: "回撤熔断", description: "", threshold: 0.2, unit: "fraction" },
  { id: "max_order_notional", label: "单笔金额", description: "", threshold: 200_000, unit: "cny" },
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

function open(account: PaperAccount | null, execution: unknown = NEVER_RUN): void {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const data = url.includes("/paper/account") ? account : url.includes("/risk/rules") ? RULES : execution;
    return new Response(data === null ? "boom" : JSON.stringify({ status: "ready", data, issues: [] }), { status: data === null ? 503 : 200 });
  }));
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><PaperAccountPage /></MemoryRouter></QueryClientProvider>);
}

const orders = (): HTMLElement => screen.getByRole("region", { name: "现在能不能下单" });
const metric = (label: string): HTMLElement => screen.getByText(label, { selector: ".iw-metric *" }).closest(".iw-metric") as HTMLElement;

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("the account", () => {
  test("shows net value, limits and holdings, with nothing to handle when nothing blocks it", async () => {
    open(paperAccount());
    expect(await screen.findByText("熔断已就位，没有触发")).toBeInTheDocument();
    expect(screen.getByText("实盘已禁用")).toBeInTheDocument();
    expect(orders()).toHaveTextContent("页面上不能下单。这里没有下单按钮");
    expect(orders()).toHaveTextContent("程序可以提交纸面委托。风险引擎已接入，熔断没有触发，账本可写。");
    expect(orders()).not.toHaveAttribute("data-rail");
    expect(metric("回撤")).toHaveTextContent("4.76%");
    expect(metric("回撤")).toHaveTextContent("上限 20%");
    expect(metric("当日亏损")).toHaveTextContent("1.96%");
    expect(screen.getByRole("row", { name: /600519\.SH 200/ })).toBeInTheDocument();
    const limits = await screen.findByRole("table", { name: "纸面账户限额" });
    expect(within(limits).getByRole("row", { name: /回撤熔断 .*在限额内 20% 4\.76% 已用 24%/ })).toBeInTheDocument();
    expect(within(limits).getByRole("row", { name: /单笔金额 .*逐笔检查 200,000 元 —/ })).toBeInTheDocument();
  });

  test("without a price source, programs are refused too, and the page does not say that they may trade", async () => {
    open(paperAccount({ marketSourceAttached: false }));
    expect(await screen.findByRole("region", { name: "现在能不能下单" })).toHaveTextContent("页面上不能下单。");
    expect(orders()).toHaveTextContent("程序提交的委托也都会被拒绝。下单接口没有接行情。");
    expect(orders()).not.toHaveTextContent("程序可以提交纸面委托");
  });

  test("a tripped switch leads with its reason, its time and how to clear it", async () => {
    open(paperAccount({}, {
      drawdownFromPeak: 0.231,
      killSwitch: { active: true, scope: "PORTFOLIO", reason: "drawdown 23.10% exceeds 20.00%", triggeredAt: "2026-09-30T06:58:12+00:00", reduceOnly: true, switches: [] },
    }));
    expect(await screen.findByText("熔断已触发（整个账户）")).toBeInTheDocument();
    const blockers = orders();
    expect(blockers).toHaveAttribute("data-rail", "danger");
    expect(blockers).toHaveTextContent("drawdown 23.10% exceeds 20.00%，2026-09-30 14:58（北京时间） 触发");
    expect(blockers).toHaveTextContent("只能减仓：买入被拒，卖出放行");
    expect(blockers).toHaveTextContent("paper-clear-kill-switch");
    expect(blockers).toHaveTextContent("页面上不能下单。");
    expect(blockers).not.toHaveTextContent("程序可以提交纸面委托");
  });

  test("a daily-loss halt is a one-session stop, not the kill switch", async () => {
    open(paperAccount({}, { dailyLossHalt: { active: true, session: "2026-09-30", limitCny: 51_000 } }));
    expect(await screen.findByText("熔断已就位，没有触发")).toBeInTheDocument();
    expect(orders()).toHaveTextContent("今天停止买入。下一个交易日自动恢复。");
  });

  test("without a risk engine every reading is unmeasured, never 0 or standing by", async () => {
    open(paperAccount({}, {
      riskEngineAttached: false, limits: null, peakEquity: null, drawdownFromPeak: null, sessionTurnover: null, sessionStartEquity: null, industryLimit: null, lastPortfolioCheck: null,
      reasons: { riskEngine: "no_risk_engine_attached: no portfolio limit is applied" },
    }));
    expect(await screen.findByText("熔断未接入")).toBeInTheDocument();
    expect(screen.queryByText(/熔断已就位/)).toBeNull();
    for (const label of ["回撤", "当日亏损", "当日换手"]) {
      expect(metric(label)).toHaveTextContent("未测量");
      expect(metric(label)).toHaveTextContent("风险引擎没有接入");
      expect(metric(label)).not.toHaveTextContent("%");
    }
    const limits = await screen.findByRole("table", { name: "纸面账户限额" });
    expect(within(limits).getAllByText("没有执行")).toHaveLength(2);
  });

  test("an unpriced holding and a missing identity say what is unknown and why", async () => {
    const reason = "no_identity_record: this HTTP paper account has no immutable identity file";
    open(paperAccount(
      { accountIdentity: { portfolioId: "paper_api", initialCash: 1_000_000, accountInstanceId: null, identitySha256: null, identityPath: "x.json", reasons: { accountInstanceId: reason } } },
      { nav: null, drawdownFromPeak: null, unpriceableSymbols: ["600519.SH"], lastPortfolioCheck: null, reasons: { nav: "unpriceable_positions: 600519.SH", drawdownFromPeak: "nav_unavailable", lastPortfolioCheck: "no_portfolio_check_run_in_this_process" } },
    ));
    expect(await screen.findByRole("region", { name: "现在能不能下单" })).toHaveTextContent("无法估值：600519.SH 没有行情。");
    expect(metric("净值（元）")).toHaveTextContent("未测量");
    const facts = screen.getByRole("complementary", { name: "账户证据" });
    expect(facts).toHaveTextContent("未记录没有账户身份文件");
    expect(facts).toHaveTextContent("来自进程配置");
    expect(facts).toHaveTextContent("没有运行过");
  });

  test("the account and a failed check have names; the codes of the account come after them", async () => {
    open(paperAccount({}, { lastPortfolioCheck: { verdict: "REJECTED", approved: false, failed_checks: ["concentration:600519.SH", "drawdown", "a_check_added_later"], decided_at: "2026-09-30T07:00:00Z", checks: [] } }));
    const facts = await screen.findByRole("complementary", { name: "账户证据" });
    expect(facts).toHaveTextContent("账户下单接口自己的模拟账户代号 paper_api");
    expect(facts).toHaveTextContent("未过项单只股票 600519.SH、回撤、a_check_added_later");
    expect(facts).toHaveTextContent("2026-09-30 15:00（北京时间）");
  });

  test("no industry map explains why every buy is refused", async () => {
    open(paperAccount({}, { industryLimit: { limit: 0.3, mode: "refuse_unmeasured", mapLoaded: false, mapSymbolCount: 0, source: null, error: null } }));
    expect(await screen.findByRole("region", { name: "现在能不能下单" })).toHaveTextContent("买入全部被拒：没有行业归属表");
  });

  test("an unreadable account is unknown, not clear", async () => {
    open(null);
    expect(await screen.findByRole("alert")).toHaveTextContent("不能当作没有触发");
    expect(screen.getByText("熔断未知")).toBeInTheDocument();
    expect(screen.getByText("实盘状态未知")).toBeInTheDocument();
    expect(screen.queryByText(/熔断已就位/)).toBeNull();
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
