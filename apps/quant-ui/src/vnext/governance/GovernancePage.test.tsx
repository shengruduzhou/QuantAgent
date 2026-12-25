import { cleanup, render, screen, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { REGISTER } from "../../test/register";
import type { GovernanceStatus } from "./blindTest";
import { GovernancePage } from "./GovernancePage";
import { readinessReason, readinessState, type ReadinessCard } from "./readiness";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const card = (key: string, state: string, reasons: string[], evidence: Record<string, unknown> = {}): ReadinessCard => ({ key, label: key, state, severity: "x", reasons, evidence });

const CARDS = [
  card("orderRisk", "WIRED", ["wiring_presence_is_not_a_runtime_pass"]),
  card("reconciliation", "NOT_CERTIFIED", ["runtime_evidence_missing:not_found"], { path: "runtime/certificates/reconciliation.json" }),
  card("modelTrust", "BLOCKED", ["pbo_above_0.25:0.886", "spa_p_value_above_0.05:missing", "a_rule_added_later:7"], { manifest: "repo/configs/live_model_trust.json" }),
];

const EVIDENCE = {
  blindTest: {
    status: "ready", recordedAt: "2026-12-24T18:45:01+09:00", laterRun: "2026-12-25",
    certificate: { decision: "FROZEN_BLIND_PAPER_ACTIVE", reason: null, dates: ["2026-07-21", "2026-07-22", "2026-08-06"], sourcePath: "runtime/paper/fresh_blind/shadow_test_certificate.json" },
    validDays: 8, requiredDays: 7, recordedSessions: 111, lastValidDate: "2026-08-07", lastFailedDay: { date: "2026-12-24", reason: "行情没有更新，没有目标委托" },
    ledgerChainValid: true, ledgerRecords: 170, scoringCertificatePasses: true, nonRoutineAccesses: 0, possibleAccesses: 0,
    firstRead: {
      requiredSessions: 120, sessions: 151, since: "2026-05-19", checkedAt: "2026-12-25T13:08:58+09:00", sourcePath: "configs/preregistered_evals.json",
      conditions: [
        { id: "sessions", label: "窗口里有足够的交易日", state: "met", value: "有 151 个，要求 120 个", who: null, todo: null, raw: null },
        { id: "frozen", label: "冻结的预测文件没有被改动", state: "unknown", value: "健康检查还没有核对过这一项", who: "自动", todo: "最早 2026-12-28 17:30（北京时间）核对。", raw: null },
        { id: "panel", label: "窗口内的行情和 ST 证据完整", state: "unmet", value: "最近一次运行时还不完整", who: "Claude", todo: "补齐行情和 ST 证据。", raw: "the panel integrity of the last run is INCOMPLETE" },
      ],
    },
    sourcePath: "runtime/paper/fresh_blind/shadow_day_registry.json",
  },
  dataset: {
    status: "ready", certificate: "FULL_UNIVERSE_GOLD_READY", generatedAt: "2026-10-03T18:51:58+00:00", rows: 10_561_245, symbols: 5790,
    dateRange: ["2016-01-04", "2026-07-23"], checks: 12, failedChecks: [], trainingPermitted: true, researchClaimsPermitted: false,
    stUncoveredExchanges: ["BJ", "SH"], sourcePath: "runtime/data/gold/full_universe_r29/quality_certificate.json",
  },
} satisfies GovernanceStatus;

function show(evidence: unknown = EVIDENCE, readiness: { status: number; cards?: ReadinessCard[] } = { status: 200, cards: CARDS }, register: unknown = REGISTER): void {
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const production = String(url).includes("production-readiness");
    const data = production ? { cards: readiness.cards } : String(url).includes("/register") ? register : evidence;
    return new Response(JSON.stringify({ status: "ready", data, issues: [] }), {
      status: production ? readiness.status : 200, headers: { "Content-Type": "application/json" },
    });
  }));
  render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><GovernancePage /></QueryClientProvider>
    </MemoryRouter>,
  );
}

const fact = async (label: string): Promise<string | null | undefined> => (await screen.findByText(label)).nextSibling?.textContent;

test("the worst condition comes first, with its reasons in plain words", async () => {
  show();
  const rows = within(await screen.findByRole("table", { name: "上线条件" })).getAllByRole("row").slice(1);
  expect(rows.map((row) => row.textContent?.slice(0, 5))).toEqual(["可信的模型", "逐单风控没", "券商对账没"]);
  expect(within(rows[0]).getByText("不满足")).toBeInTheDocument();
  expect(within(rows[0]).getByText("过拟合概率（PBO）0.886，上限 0.25")).toBeInTheDocument();
  expect(within(rows[0]).getByText("优越性检验（SPA）的 p 值没有记录，上限 0.05")).toBeInTheDocument();
  expect(within(rows[0]).getByText("a_rule_added_later:7")).toBeInTheDocument(); // an unknown rule is never dropped
  expect(within(rows[2]).getByText("没有证据")).toBeInTheDocument();
});

// There is one for the paper account, and its page speaks of it.
test("what does not exist is an order interface for live trading", () => {
  expect(readinessReason("product_policy_live_disabled")).toBe("产品策略禁用实盘，没有实盘的下单接口");
});

test("only a certified state reads as satisfied", () => {
  for (const state of ["BLOCKED", "NOT_CERTIFIED", "NOT_CONFIGURED", "WIRED", "EXPIRED", "INVALID", "KILLED", "NOT_ARMED", "ARMED", "A_NEW_STATE"]) {
    expect(readinessState(card("x", state, [])).tone, state).not.toBe("success");
  }
  expect(readinessState(card("x", "CLEAN", [])).tone).toBe("success");
});

test("every condition of the first read is listed with its value, the open ones first, and all met does not grant it", async () => {
  show();
  const region = await screen.findByRole("region", { name: "揭盲的条件" });
  expect(region).toHaveTextContent("还不能揭盲：1 个条件没有满足，1 个不知道。");
  expect(within(region).getAllByRole("listitem").map((item) => item.textContent)).toEqual([
    "没有满足窗口内的行情和 ST 证据完整最近一次运行时还不完整Claude：补齐行情和 ST 证据。", // who goes on, and with what
    "不知道冻结的预测文件没有被改动健康检查还没有核对过这一项自动：最早 2026-12-28 17:30（北京时间）核对。", // the record exists; the field does not
    "已满足窗口里有足够的交易日有 151 个，要求 120 个",
  ]);
  expect(region).toHaveTextContent("由这个版本运行后的第一次健康检查核对。现在不能预告结果。");
  expect(region).toHaveTextContent("另有条件程序不核对：候选定义自冻结后没有变化"); // the thirteen are not all there is
  expect(within(region).getAllByRole("listitem")[0]).toHaveAttribute("title", "the panel integrity of the last run is INCOMPLETE");
  expect(screen.getByText("正式研究结论").nextSibling?.textContent).toBe("不可以北交所和沪市没有带日期的 ST 证据");
  cleanup();
  const conditions = EVIDENCE.blindTest.firstRead.conditions.map((condition) => ({ ...condition, state: "met" as const }));
  show({ ...EVIDENCE, blindTest: { ...EVIDENCE.blindTest, firstRead: { ...EVIDENCE.blindTest.firstRead, conditions } } });
  expect(await fact("揭盲")).toBe("文件能证明的条件都已满足。其余条件由人核对，揭盲之前先登记。");
  expect(screen.queryByText(/现在不能预告结果/)).toBeNull();
});

test("deviations and settled questions are shown with their notes, or as unreadable", async () => {
  show();
  expect(await within(await screen.findByRole("region", { name: "盲测的偏离" })).findByRole("listitem")).toHaveTextContent(/^恢复整理期排除你决定的。 D-F3$/); // the name first, the code last
  expect(screen.getByRole("region", { name: "你已经决定的事" })).toHaveTextContent("2026-12-24是否启用备用名单？启用，最多 10 个交易日。");
  cleanup();
  show(EVIDENCE, { status: 200, cards: CARDS }, { ...REGISTER, deviations: null, decisions: null });
  expect(await screen.findAllByText("读不到登记，不代表没有。")).toHaveLength(2);
});

test.each([
  ["FROZEN_BLIND_PAPER_ACTIVE", null, "通过依据 2026-07-21 至 2026-08-06 的 3 个有效日，不说明现在运行正常"],
  ["FROZEN_BLIND_PAPER_NOT_READY_LEDGER", null, "不成立账本哈希链断开"],
  ["FROZEN_BLIND_PAPER_NOT_READY_DATA", null, "不成立打分一致性证书没有通过"],
  ["FROZEN_BLIND_PAPER_NOT_READY_DAYS", null, "不成立有效交易日不够"],
  [null, "证书早于最近一次登记", "没有测量证书早于最近一次登记"],
  ["A_DECISION_ADDED_LATER", null, "没有测量不认识证书的结论 A_DECISION_ADDED_LATER"],
])("the operating test says what its certificate decided: %s", async (decision, reason, shown) => {
  show({ ...EVIDENCE, blindTest: { ...EVIDENCE.blindTest, certificate: { ...EVIDENCE.blindTest.certificate, decision, reason } } });
  expect(await fact("运行测试")).toBe(shown);
});

test("an unreadable ledger line is a possible access, not a clean zero", async () => {
  show({ ...EVIDENCE, blindTest: { ...EVIDENCE.blindTest, possibleAccesses: 2 } });
  expect(await fact("登记在案的提前读取")).toMatch(/^可能有 2 次账本有 2 行读不出来/);
  cleanup();
  show({ ...EVIDENCE, blindTest: { ...EVIDENCE.blindTest, nonRoutineAccesses: 1, possibleAccesses: 2 } });
  expect(await fact("登记在案的提前读取")).toMatch(/^至少 1 次账本有 2 行读不出来/);
  cleanup();
  show();
  // nothing records a read of the key by itself, so a zero is only what was registered
  expect(await fact("登记在案的提前读取")).toMatch(/^登记了 0 次.*不能证明没人看过$/);
});

test("what was not recorded is not shown as zero or as passed", async () => {
  show({ ...EVIDENCE, blindTest: { ...EVIDENCE.blindTest, nonRoutineAccesses: null, possibleAccesses: null, ledgerChainValid: null, validDays: null } });
  expect(await fact("登记在案的提前读取")).toBe("没有审计");
  expect(screen.getByText("每日记录").nextSibling?.textContent).toMatch(/^未知/);
  expect(screen.getByText("流水线全部正常的日子").nextSibling?.textContent).toMatch(/^未记录/);
});

test("days in the window and days the pipeline worked are two counts, and an old record carries its date", async () => {
  show();
  expect(await fact("窗口内的交易日")).toMatch(/^151 天从 2026-05-19 起。揭盲要求至少 120 天，按这个数算/);
  const shown = await fact("流水线全部正常的日子");
  expect(shown).toMatch(/^8 天只用于运行测试，要求 7 天。.*共登记 111 个交易日，最近一个正常日 2026-08-07/);
  expect(shown).toContain("2026-12-24 不算正常日，当时行情没有更新，没有目标委托。 2026-12-25 的运行在这之后，还没有登记。");
  expect(await fact("每日记录")).toBe("没有被改动截至 2026-12-24 的 170 条记录");
  expect(screen.getByText("四个候选策略是什么").closest("details")).not.toHaveAttribute("open");
});

test("a missing record is unknown and names the file", async () => {
  show({ ...EVIDENCE, dataset: { status: "unknown", reason: "没有质量证书", sourcePath: "runtime/x.json" } });
  expect(await screen.findByText("未知：没有质量证书。")).toBeInTheDocument();
  expect(screen.getByText("runtime/x.json")).toBeInTheDocument();
  expect(screen.queryByText("可以")).toBeNull();
});

test("unreadable conditions are an error, not an empty list of problems", async () => {
  show(EVIDENCE, { status: 500 });
  expect(await screen.findByText("读不到上线条件")).toBeInTheDocument();
  expect(screen.getByText(/读不到不代表满足/)).toBeInTheDocument();
});
