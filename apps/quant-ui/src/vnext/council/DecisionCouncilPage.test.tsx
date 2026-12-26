import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { CouncilFinding, CouncilOverride, CouncilReview, CouncilRoster, FusionSearch, JudgedRun } from "../../api/types";
import { RUN, WITHDRAWN_RUN } from "../../test/run";
import { DecisionCouncilPage } from "./DecisionCouncilPage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const HASH = "a".repeat(64);
const FINDING_HASH = "b".repeat(64);
/** Written out on purpose: the protocol is a contract, not whatever the page happens to list. */
const LABELS: Record<string, string> = {
  data_acquisition: "数据采购", data_quality: "数据质量", microstructure: "市场微观结构",
  factor_integrity: "因子完整性", model_validation: "模型验证", fusion_search: "搜索统计",
  portfolio_risk: "组合风险", execution_realism: "执行可实现性", challenger: "独立挑战者",
  compliance: "合规与模型风险", governance: "决策主席",
};

const ROSTER: CouncilRoster = {
  protocolVersion: 2, policyFingerprint: HASH, protocolEffectiveAt: "2026-08-27",
  roles: Object.entries(LABELS).map(([id, label]) => ({ id, label, domain: `${label}的职责`, vetoScope: `${label}的否决范围`, veto: true, phase: "data_admission", introducedInProtocol: 2 })),
  thresholds: { maxPbo: 0.25 },
};

const finding = (roleId: string, change: Partial<CouncilFinding> = {}): CouncilFinding => ({
  roleId, verdict: "pass", headline: `${LABELS[roleId]}没有问题`, detail: "证据完整。", evidence: { checked: true }, nextAction: "", findingHash: FINDING_HASH, ...change,
});

function review(changes: Record<string, Partial<CouncilFinding>> = {}, overrides: CouncilOverride[] = []): CouncilReview {
  return {
    protocolVersion: 2, policyFingerprint: HASH, protocolEffectiveAt: "2026-08-27", roles: ROSTER.roles, thresholds: ROSTER.thresholds, overrides,
    subject: { type: "strategy_run", id: RUN.runId, path: RUN.outputDir, contentHash: HASH, candidateId: null, candidateLabel: null },
    findings: Object.keys(LABELS).map((id) => finding(id, changes[id])),
    decision: {
      state: "BLOCKED", summary: "1 个智能体否决：因子完整性", blockedRoles: ["factor_integrity"], unknownRoles: ["fusion_search"], warnedRoles: [],
      overriddenRoles: [], researchMayContinue: true, eligibleForHumanGate: false, liveEligible: false,
    },
  };
}

const BLOCKED = { factor_integrity: { verdict: "blocked" as const, headline: "结论主要来自一个因子", evidence: { singleFactorDominance: 0.72 }, nextAction: "扩大因子集合" } };
const UNKNOWN = { fusion_search: { verdict: "unknown" as const, headline: "过拟合检验不完整", evidence: { pbo: null } } };
const SEARCH: FusionSearch = {
  id: "search_1", path: "x", generatedAt: "2026-12-01T00:00:00+00:00", standing: "unverified", standingReasons: ["没有测量：SPA 检验 p 值"],
  evaluation: null, horizonDays: 5, topK: 30, nTrials: 4, headline: "融合跑赢了最好的单因子", preferred: { id: "ic_weighted", label: "IC 加权", isControl: false, excessReturn: 0.14 },
};

interface Scenario { runs?: JudgedRun[]; searches?: FusionSearch[]; reviewed?: CouncilReview; roster?: CouncilRoster; path?: string }

function open({ runs = [RUN], searches = [], reviewed = review({ ...BLOCKED, ...UNKNOWN }), roster = ROSTER, path = "/council" }: Scenario = {}): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const data = url.includes("/council/roster") ? roster : url.includes("/council/review") ? reviewed : url.includes("/council/overrides") ? {} : url.includes("/fusion/runs") ? searches : runs;
    return new Response(JSON.stringify({ status: "ready", data, issues: [] }), { headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetchMock);
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}><DecisionCouncilPage /></MemoryRouter>
    </QueryClientProvider>,
  );
  return fetchMock;
}

const role = async (label: string): Promise<HTMLElement> => (await screen.findByText(label)).closest("li")!;
const urls = (fetchMock: ReturnType<typeof vi.fn>): string[] => fetchMock.mock.calls.map(([url]) => String(url));
const posts = (fetchMock: ReturnType<typeof vi.fn>): unknown[][] => fetchMock.mock.calls.filter(([, init]) => (init as RequestInit)?.method === "POST");

async function openOverride(label: string): Promise<HTMLElement> {
  const row = await role(label);
  fireEvent.click(within(row).getByRole("button", { name: `${label}的依据` }));
  expect(within(row).getByRole("button", { name: `收起${label}的依据` })).toHaveTextContent("收起");
  fireEvent.click(within(row).getByText("人工改判"));
  return row;
}

function fill(row: HTMLElement, reason: string): void {
  fireEvent.change(within(row).getByLabelText("决策人"), { target: { value: "研究员甲" } });
  fireEvent.change(within(row).getByLabelText(/理由/), { target: { value: reason } });
}

test("strategy runs and fusion searches are both reviewed, each through its own route", async () => {
  const fetchMock = open({ searches: [SEARCH] });
  expect(await role("数据质量")).toHaveTextContent("通过");
  expect(urls(fetchMock).some((url) => url.endsWith(`/council/review/run/${RUN.runId}`))).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "search_1" }));
  await waitFor(() => expect(urls(fetchMock).some((url) => url.endsWith("/council/review/fusion/search_1"))).toBe(true));
});

test("a withdrawn run is reviewed only when asked for, under its notice", async () => {
  open({ runs: [WITHDRAWN_RUN] });
  expect(await screen.findByText("现有 1 次运行全部作废，不能晋级。")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "显示作废 1" }));
  expect(await screen.findByRole("note")).toHaveTextContent("作废，数字不能引用。");
});

test("missing evidence is never shown as a pass", async () => {
  open();
  const row = await role("搜索统计");
  expect(within(row).getByText("证据不足")).toBeInTheDocument();
  expect(within(row).queryByText("通过")).toBeNull();
  expect(screen.getByRole("complementary")).toHaveTextContent("1 个智能体否决：因子完整性。可以继续研究，不能晋级。");
});

test("each verdict exposes the evidence it read and its next step", async () => {
  open();
  const row = await role("因子完整性");
  expect(row).toHaveTextContent("下一步：扩大因子集合");
  fireEvent.click(within(row).getByRole("button", { name: "因子完整性的依据" }));
  expect(within(row).getByText("singleFactorDominance")).toBeInTheDocument();
  expect(within(row).getByText("0.72")).toBeInTheDocument();
});

test("an override shows both verdicts, who decided, and stays on record", async () => {
  const by = { verdict: "warn" as const, reason: "下游回测会重新检查集中度。", author: "研究员甲", recordedAt: "2026-12-06T01:00:00+00:00", findingHash: FINDING_HASH };
  open({
    reviewed: review(
      { factor_integrity: { ...BLOCKED.factor_integrity, override: { ...by, replacedVerdict: "blocked" } } },
      [{ ...by, subjectType: "strategy_run", subjectId: RUN.runId, subjectContentHash: HASH, candidateId: null, roleId: "factor_integrity", originalVerdict: "blocked", protocolVersion: 2, policyFingerprint: HASH, effective: false }],
    ),
  });
  expect(await screen.findByText("人工改判：否决 → 保留意见")).toBeInTheDocument();
  const log = screen.getByRole("region", { name: "改判记录" });
  expect(log).toHaveTextContent("改判为保留意见（已失效）");
  expect(log).toHaveTextContent("研究员甲，2026-12-06 09:00（北京时间）：下游回测会重新检查集中度。");
});

test("an override needs an author and a real reason, and posts its exact scope", async () => {
  const fetchMock = open();
  const row = await openOverride("因子完整性");
  const submit = within(row).getByRole("button", { name: "记录改判" });
  expect(submit).toBeDisabled();
  fill(row, "太短");
  expect(submit).toBeDisabled();
  fill(row, "下游回测会重新检查集中度。");
  fireEvent.click(submit);
  await waitFor(() => expect(posts(fetchMock)).toHaveLength(1));
  expect(JSON.parse(String((posts(fetchMock)[0][1] as RequestInit).body))).toEqual({
    subjectType: "strategy_run", subjectId: RUN.runId, subjectContentHash: HASH, candidateId: null, roleId: "factor_integrity", findingHash: FINDING_HASH,
    originalVerdict: "blocked", verdict: "warn", reason: "下游回测会重新检查集中度。", author: "研究员甲", protocolVersion: 2, policyFingerprint: HASH,
  });
});

test("missing evidence can only be turned into a veto", async () => {
  const fetchMock = open();
  const row = await openOverride("搜索统计");
  expect(within(row).getByLabelText("改判为")).toHaveValue("blocked");
  expect(within(row).getByRole("option", { name: "通过" })).toBeDisabled();
  fill(row, "缺少试验记录，等补齐后再审查。");
  // A synthetic event gets past the disabled option; the form must still refuse.
  fireEvent.change(within(row).getByLabelText("改判为"), { target: { value: "warn" } });
  fireEvent.click(within(row).getByRole("button", { name: "记录改判" }));
  expect(await within(row).findByRole("alert")).toHaveTextContent("证据不足只能改判为否决");
  expect(posts(fetchMock)).toHaveLength(0);
  fireEvent.change(within(row).getByLabelText("改判为"), { target: { value: "blocked" } });
  fireEvent.click(within(row).getByRole("button", { name: "记录改判" }));
  await waitFor(() => expect(posts(fetchMock)).toHaveLength(1));
});

test.each([
  ["a role is missing", { roster: { ...ROSTER, roles: ROSTER.roles.slice(0, 10) } }, "智能体名单缺失、重复或顺序不对"],
  ["a verdict is missing", { reviewed: { ...review(), findings: review().findings.slice(1) } }, "没有收到全部 11 个智能体的裁决"],
  ["the bars moved", { reviewed: { ...review(), policyFingerprint: "c".repeat(64) } }, "晋级标准在审查期间变了"],
  ["the protocol is older", { reviewed: { ...review(), protocolVersion: 1 } }, "不是按第 2 版协议做的"],
])("a review is unusable when %s", async (_, scenario, message) => {
  open(scenario);
  expect(await screen.findByText("这份裁决不能使用")).toBeInTheDocument();
  expect(screen.getByText(new RegExp(message))).toBeInTheDocument();
  expect(screen.queryByText("组合风险")).toBeNull();
});

test("with nothing to review it says what comes first, who will check and by which rules", async () => {
  const [first, second, ...others] = ROSTER.roles;
  open({ runs: [], roster: { ...ROSTER, roles: [first, { ...second, veto: false }, ...others] } });
  expect(await screen.findByText("还没有可以审查的结果")).toBeInTheDocument();
  const agents = await screen.findByRole("table", { name: "议事会的智能体" });
  expect(within(agents).getAllByRole("row")).toHaveLength(12);
  const row = (label: string): HTMLElement => within(agents).getByRole("row", { name: new RegExp(`^${label}`) });
  expect(row("数据采购")).toHaveTextContent("数据采购的职责数据采购的否决范围");
  expect(row("数据质量")).toHaveTextContent("没有否决权");
  expect(screen.getByText("11 个，10 个有否决权")).toBeInTheDocument();
  expect(screen.getByRole("region", { name: "怎么裁决" })).toHaveTextContent("不使用语言模型");
  expect(within(screen.getByRole("table", { name: "晋级标准" })).getByRole("row", { name: "过拟合概率（PBO）上限 0.25" })).toBeInTheDocument();
});
