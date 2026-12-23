import { cleanup, render, screen, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { GovernancePage, type GovernanceStatus } from "./GovernancePage";
import { readinessState, type ReadinessCard } from "./readiness";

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
    status: "ready", recordedAt: "2026-12-22T18:45:01+09:00",
    certificate: { decision: "FROZEN_BLIND_PAPER_ACTIVE", reason: null, dates: ["2026-07-21", "2026-07-22", "2026-08-06"], sourcePath: "runtime/paper/fresh_blind/shadow_test_certificate.json" },
    validDays: 8, requiredDays: 7, recordedDays: 115, lastValidDate: "2026-08-07",
    ledgerChainValid: true, ledgerRecords: 170, scoringCertificatePasses: true, nonRoutineAccesses: 0, possibleAccesses: 0,
    firstRead: { requiredSessions: 120, panelIntegrity: "failed", sourcePath: "configs/preregistered_evals.json" },
    sourcePath: "runtime/paper/fresh_blind/shadow_day_registry.json",
  },
  dataset: {
    status: "ready", certificate: "FULL_UNIVERSE_GOLD_READY", generatedAt: "2026-10-03T18:51:58+00:00", rows: 10_561_245, symbols: 5790,
    dateRange: ["2016-01-04", "2026-07-23"], checks: 12, failedChecks: [], trainingPermitted: true, researchClaimsPermitted: false,
    stUncoveredExchanges: ["BJ", "SH"], sourcePath: "runtime/data/gold/full_universe_r29/quality_certificate.json",
  },
} satisfies GovernanceStatus;

function show(evidence: unknown = EVIDENCE, readiness: { status: number; cards?: ReadinessCard[] } = { status: 200, cards: CARDS }): void {
  vi.stubGlobal("fetch", vi.fn(async (url: string) => {
    const production = String(url).includes("production-readiness");
    return new Response(JSON.stringify({ status: "ready", data: production ? { cards: readiness.cards } : evidence, issues: [] }), {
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
  expect(within(rows[0]).getByText("优越性检验（SPA）p 值没有记录，上限 0.05")).toBeInTheDocument();
  expect(within(rows[0]).getByText("a_rule_added_later:7")).toBeInTheDocument(); // an unknown rule is never dropped
  expect(within(rows[2]).getByText("没有证据")).toBeInTheDocument();
});

test("only a certified state reads as satisfied", () => {
  for (const state of ["BLOCKED", "NOT_CERTIFIED", "NOT_CONFIGURED", "WIRED", "EXPIRED", "INVALID", "KILLED", "NOT_ARMED", "ARMED", "A_NEW_STATE"]) {
    expect(readinessState(card("x", state, [])).tone, state).not.toBe("success");
  }
  expect(readinessState(card("x", "CLEAN", [])).tone).toBe("success");
});

test("incomplete data forbids the first read, and complete data does not grant it", async () => {
  show();
  expect(await fact("首次揭盲")).toMatch(/^还不能.*面板完整性没有通过/);
  expect(screen.getByText("正式研究结论").nextSibling?.textContent).toBe("不可以北交所、沪市没有带日期的 ST 证据");
  cleanup();
  const complete = { ...EVIDENCE.blindTest, firstRead: { ...EVIDENCE.blindTest.firstRead, panelIntegrity: "ok" } };
  show({ ...EVIDENCE, blindTest: complete });
  expect(await fact("首次揭盲")).toMatch(/^等待人工裁决.*其余条件由 scripts\/fresh_blind_status\.py 逐项检查/);
  cleanup();
  show({ ...EVIDENCE, blindTest: { ...complete, ledgerChainValid: false } });
  expect(await fact("首次揭盲")).toMatch(/^还不能.*账本哈希链断开/);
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
  expect(await fact("非例行访问")).toMatch(/^可能有 2 次账本有 2 行读不出来/);
  cleanup();
  show({ ...EVIDENCE, blindTest: { ...EVIDENCE.blindTest, nonRoutineAccesses: 1, possibleAccesses: 2 } });
  expect(await fact("非例行访问")).toMatch(/^至少 1 次账本有 2 行读不出来/);
  cleanup();
  show();
  // nothing records a read of the key by itself, so a zero is only what was registered
  expect(await fact("非例行访问")).toMatch(/^登记了 0 次.*不能证明没人看过$/);
});

test("what was not recorded is not shown as zero or as passed", async () => {
  show({ ...EVIDENCE, blindTest: { ...EVIDENCE.blindTest, nonRoutineAccesses: null, possibleAccesses: null, ledgerChainValid: null, validDays: null } });
  expect(await fact("非例行访问")).toBe("没有审计");
  expect(screen.getByText("账本").nextSibling?.textContent).toMatch(/^未记录/);
  expect(screen.getByText("有效交易日").nextSibling?.textContent).toMatch(/^未记录/);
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
