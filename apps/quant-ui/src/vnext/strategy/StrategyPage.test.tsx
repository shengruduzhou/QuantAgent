import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { JudgedRun, StrategyDraft, StrategyManifestSummary, StrategyValidation } from "../../api/types";
import { WITHDRAWN_RUN } from "../../test/run";
import { DEFAULT_DRAFT } from "./draft";
import { StrategyPage } from "./StrategyPage";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const DEFAULTS = {
  marketPanelPath: "runtime/r29/panel.parquet", labelsPath: "runtime/r29/labels.parquet", symbolsFile: "runtime/pilot.txt",
  horizons: [1, 5, 20], start: "2016-01-04", end: "2026-07-23", rows: 10_561_245, symbols: 5790,
};
/** Written out on purpose: the roster is a contract, not whatever the server lists. */
const COUNCIL = [
  "data_acquisition", "data_quality", "microstructure", "factor_integrity", "model_validation", "fusion_search",
  "portfolio_risk", "execution_realism", "challenger", "compliance", "governance",
].map((id) => ({ id, label: id, status: "ready" as const, finding: "" }));
const READY: StrategyValidation = {
  councilProtocolVersion: 2, councilPolicyFingerprint: "a".repeat(64), valid: true, issues: [], availableHorizons: [1, 5, 20],
  evaluation: { start: "2025-02-10", end: "2025-07-31", days: 120, readsUntil: "2025-08-29" }, decisionCouncil: COUNCIL,
};
const SEALED: StrategyValidation = {
  ...READY, valid: false,
  issues: [{ code: "labels_without_end_dates", severity: "blocking", title: "标签没有写明结束日期", detail: "无法证明它们没用到盲测期的价格。" }],
  decisionCouncil: COUNCIL.map((role) => (role.id === "model_validation" ? { ...role, label: "模型验证", status: "blocked", finding: "标签没有写明结束日期" } : role)),
};
const SAVED = {
  id: "alpha-one", name: "多因子周频", version: "v2", versionCount: 2, runCount: 1, createdAt: "2026-08-01T03:00:00+00:00", updatedAt: "2026-08-01T03:00:00+00:00",
  humanApproved: true, valid: true, draft: { ...DEFAULT_DRAFT, name: "多因子周频", nSplits: 8, humanApproved: true },
} as unknown as StrategyManifestSummary;

interface Call { method: string; url: string; body: StrategyDraft }

function open({ check = READY, saved = [], runs = [], path = "/strategy", refuse }: {
  check?: StrategyValidation | ((draft: StrategyDraft) => StrategyValidation);
  saved?: StrategyManifestSummary[];
  runs?: JudgedRun[];
  path?: string;
  refuse?: { path: string; status: number; detail: unknown };
} = {}): Call[] {
  const calls: Call[] = [];
  const stored = [...saved];
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const body = init?.body ? JSON.parse(String(init.body)) as StrategyDraft : {} as StrategyDraft;
    if (method !== "GET") calls.push({ method, url, body });
    if (refuse && url.includes(refuse.path)) return new Response(JSON.stringify({ detail: refuse.detail }), { status: refuse.status, headers: { "Content-Type": "application/json" } });
    const keep = (): StrategyManifestSummary => {
      const kept = { ...SAVED, id: body.id ?? "strategy-1a2b3c", name: body.name, draft: body };
      stored.splice(0, stored.length, kept);
      return kept;
    };
    const data = url.includes("/strategies/validate") ? (typeof check === "function" ? check(body) : check)
      : url.includes("/strategies/defaults") ? DEFAULTS
        : url.includes("/strategies/launch") ? { strategy: keep(), run: { runId: "run_new" } }
          : url.includes("/strategies/runs") ? runs
            : method === "DELETE" ? (stored.splice(0), { archivedTo: "runtime/archives/strategies/alpha-one_1" })
              : method === "POST" ? keep() : stored;
    return new Response(JSON.stringify({ status: "ready", data, issues: [] }), { headers: { "Content-Type": "application/json" } });
  }));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}><StrategyPage /></MemoryRouter>
    </QueryClientProvider>,
  );
  return calls;
}

const launchButton = (): HTMLElement => screen.getByRole("button", { name: "启动" });
const approval = (): HTMLElement => screen.getByRole("checkbox", { name: /批准这一次研究运行/ });
const type = (label: string, value: string): void => {
  fireEvent.change(screen.getByLabelText(label), { target: { value } });
  fireEvent.blur(screen.getByLabelText(label));
};

test("a new strategy is checked at once, on the certified build and the pilot list", async () => {
  const calls = open({ check: SEALED });
  expect(await screen.findByRole("heading", { name: "现在不能启动" })).toBeInTheDocument();
  expect(calls[0].body).toMatchObject({ marketPanelPath: "runtime/r29/panel.parquet", labelsPath: "runtime/r29/labels.parquet", universeSymbolsFile: "runtime/pilot.txt", model: "ridge", humanApproved: false });
  const panel = screen.getByRole("region", { name: "启动检查" });
  expect(panel).toHaveTextContent("标签没有写明结束日期无法证明它们没用到盲测期的价格。");
  expect(panel).toHaveTextContent("反对的智能体模型验证：标签没有写明结束日期"); // an objection without its reason tells nothing
  expect(panel).toHaveTextContent("启动后到研究运行看进度，完成后结果也在那里。");
  expect(within(panel).getByRole("link", { name: "研究运行" })).toHaveAttribute("href", "/runs");
  expect(panel).toHaveTextContent("2025-02-10 至 2025-07-31120 个交易日，用到 2025-08-29 的价格");
  expect(approval()).toBeDisabled();
  expect(launchButton()).toBeDisabled();
});

test("launching needs an approval, and any change withdraws it", async () => {
  const calls = open();
  await screen.findByRole("heading", { name: "可以启动" });
  expect(launchButton()).toBeDisabled();
  fireEvent.click(approval());
  expect(launchButton()).toBeEnabled();

  type("研究假设", "低波动股票在震荡市里回撤更小");
  expect(approval()).not.toBeChecked();
  expect(launchButton()).toBeDisabled();

  await waitFor(() => expect(approval()).toBeEnabled());
  fireEvent.click(approval());
  fireEvent.click(launchButton());
  expect(await screen.findByRole("link", { name: /查看进度/ })).toHaveAttribute("href", "/runs?run=run_new#chosen");
  const launched = calls.find((call) => call.url.endsWith("/strategies/launch"));
  expect(launched?.body).toMatchObject({ humanApproved: true, hypothesis: "低波动股票在震荡市里回撤更小" });
  // One approval, one run.
  expect(launchButton()).toBeDisabled();
});

test("an answer about the previous draft does not allow a launch", async () => {
  let release: () => void = () => undefined;
  open();
  await screen.findByRole("heading", { name: "可以启动" });
  const answered = vi.mocked(fetch).getMockImplementation();
  vi.mocked(fetch).mockImplementation(async (input, init) => {
    if (String(input).includes("/validate")) await new Promise<void>((resolve) => { release = resolve; });
    return answered?.(input, init) as Promise<Response>;
  });
  fireEvent.change(screen.getByLabelText("因子库"), { target: { value: "basic" } });
  expect(await screen.findByRole("heading", { name: "正在检查" })).toBeInTheDocument();
  expect(approval()).toBeDisabled();
  release();
  expect(await screen.findByRole("heading", { name: "可以启动" })).toBeInTheDocument();
});

test("an approval does not outlive the answer it was given for", async () => {
  let answer = READY;
  open({ check: () => answer });
  await screen.findByRole("heading", { name: "可以启动" });
  fireEvent.click(approval());
  expect(launchButton()).toBeEnabled();
  // The same draft is checked again, here because the window regained focus.
  answer = SEALED;
  fireEvent(document, new Event("visibilitychange", { bubbles: true }));
  expect(await screen.findByRole("heading", { name: "现在不能启动" })).toBeInTheDocument();
  expect(launchButton()).toBeDisabled();
});

test("a repair changes the draft and asks the server again", async () => {
  const calls = open({
    check: (draft) => (draft.nSplits < 9 ? {
      ...READY, valid: false,
      issues: [{ code: "insufficient_oos_days", severity: "blocking", title: "滚动折数不够", detail: "至少 9 折。", evidence: { minimumSplits: 9 } }],
    } : READY),
  });
  fireEvent.click(await screen.findByRole("button", { name: "改为 9 折" }));
  expect(await screen.findByRole("heading", { name: "可以启动" })).toBeInTheDocument();
  expect(calls.at(-1)?.body.nSplits).toBe(9);
});

test.each([
  ["a role is missing", { decisionCouncil: COUNCIL.slice(1) }],
  ["the protocol is older", { councilProtocolVersion: 1 }],
  ["the policy has no fingerprint", { councilPolicyFingerprint: "" }],
])("it does not launch when %s", async (_, drift) => {
  open({ check: { ...READY, ...drift } });
  expect(await screen.findByText(/议事会协议和本页不一致/)).toBeInTheDocument();
  expect(screen.getByRole("heading", { name: "现在不能启动" })).toBeInTheDocument();
  expect(approval()).toBeDisabled();
});

test("a check that fails says so and allows nothing", async () => {
  open({ refuse: { path: "/strategies/validate", status: 500, detail: "标签文件损坏" } });
  expect(await screen.findByRole("heading", { name: "检查没有完成" })).toBeInTheDocument();
  expect(screen.getByRole("region", { name: "启动检查" })).toHaveTextContent("标签文件损坏");
  expect(approval()).toBeDisabled();
});

test("numbers reach the server only when they are complete and in range", async () => {
  const calls = open();
  await screen.findByRole("heading", { name: "可以启动" });
  const checks = calls.length;
  const limit = screen.getByLabelText("单票上限（%）");
  fireEvent.change(limit, { target: { value: "9" } });
  fireEvent.change(limit, { target: { value: "90" } });
  fireEvent.blur(limit);
  expect(limit).toBeInvalid();
  expect(calls).toHaveLength(checks);
  type("单票上限（%）", "8");
  await waitFor(() => expect(calls.at(-1)?.body.maxWeightPerName).toBe(0.08));
  type("持仓数量候选", "50, 20 20");
  await waitFor(() => expect(calls.at(-1)?.body.topKCandidates).toEqual([20, 50]));
});

test("nothing is saved or launched while a field holds a number that does not count", async () => {
  const calls = open();
  await screen.findByRole("heading", { name: "可以启动" });
  fireEvent.click(approval());
  type("滚动折数", "50");
  const checks = calls.length;
  for (const name of ["启动", "保存"]) {
    const [button, field] = [screen.getByRole("button", { name }), screen.getByLabelText("滚动折数")];
    button.focus();
    fireEvent.click(button);
    expect(field).toHaveFocus();
    expect(field.closest("details")).toHaveAttribute("open"); // it may be folded away
    field.closest("details")?.removeAttribute("open");
  }
  expect(calls).toHaveLength(checks);
  type("滚动折数", "9");
  await waitFor(() => expect(approval()).toBeEnabled());
  fireEvent.click(approval());
  fireEvent.click(launchButton());
  await waitFor(() => expect(calls.find((call) => call.url.endsWith("/strategies/launch"))?.body.nSplits).toBe(9));
});

test("the switch for intraday trading says that the research result was negative", async () => {
  open();
  expect(await screen.findByLabelText("T+1 合规做 T")).toHaveAccessibleDescription(/没有可实现的收益/);
});

test("a saved strategy opens with its last conclusion and without its old approval", async () => {
  const calls = open({ saved: [SAVED], runs: [{ ...WITHDRAWN_RUN, strategyId: "alpha-one" }], path: "/strategy?strategy=alpha-one" });
  const saved = await screen.findByRole("region", { name: "已保存的策略" });
  await waitFor(() => expect(saved).toHaveTextContent("作废 走完全程，但没有通过验收"));
  expect(within(saved).getByRole("link", { name: /查看运行/ })).toHaveAttribute("href", "/runs?run=run_old#chosen");
  expect(screen.getByLabelText("名称")).toHaveValue("多因子周频");
  expect(calls[0].body).toMatchObject({ id: "alpha-one", nSplits: 8, humanApproved: false });
  expect(approval()).not.toBeChecked();
});

test("saving again adds a version even after a rename", async () => {
  const calls = open();
  await screen.findByRole("heading", { name: "可以启动" });
  type("名称", "低频反转");
  fireEvent.click(screen.getByRole("button", { name: "保存" }));
  await waitFor(() => expect(screen.getByLabelText("策略")).toHaveValue("strategy-1a2b3c"));
  // The address now names the strategy; the editor is still the one that saved it.
  expect(screen.getByText("已保存为新版本。")).toBeInTheDocument();
  type("名称", "低频反转二");
  fireEvent.click(screen.getByRole("button", { name: "保存" }));
  await waitFor(() => expect(calls.filter((call) => call.url.endsWith("/strategies"))).toHaveLength(2));
  expect(calls.filter((call) => call.url.endsWith("/strategies")).map((call) => call.body.id)).toEqual([undefined, "strategy-1a2b3c"]);
});

test("a refused launch gives the server's reasons", async () => {
  open({ refuse: { path: "/strategies/launch", status: 422, detail: { message: "现在不能启动", errors: ["标签没有写明结束日期"] } } });
  await screen.findByRole("heading", { name: "可以启动" });
  fireEvent.click(approval());
  fireEvent.click(launchButton());
  expect(await screen.findByText(/现在不能启动；标签没有写明结束日期/)).toBeInTheDocument();
  expect(screen.queryByRole("link", { name: /查看进度/ })).toBeNull();
});

test("archiving asks first, and deletes run files only when told to", async () => {
  const calls = open({ saved: [SAVED], path: "/strategy?strategy=alpha-one" });
  fireEvent.click(await screen.findByRole("button", { name: "归档" }));
  expect(screen.getByRole("button", { name: "取消" })).toHaveFocus();
  fireEvent.click(document.activeElement!);
  expect(screen.getByRole("button", { name: "归档" })).toHaveFocus();
  fireEvent.click(document.activeElement!);
  expect(calls.some((call) => call.method === "DELETE")).toBe(false);
  fireEvent.click(screen.getByRole("checkbox", { name: /同时删除 1 次运行写出的文件/ }));
  fireEvent.click(screen.getByRole("button", { name: "归档并删除文件" }));
  expect(await screen.findByText("已归档到 runtime/archives/strategies/alpha-one_1。")).toBeInTheDocument();
  expect(calls.find((call) => call.method === "DELETE")?.url).toMatch(/\/strategies\/alpha-one\?deleteOutputs=true$/);
});

test("files the server will not delete keep the strategy where it is, with the reason", async () => {
  open({ saved: [SAVED], path: "/strategy?strategy=alpha-one", refuse: { path: "/strategies/alpha-one?deleteOutputs", status: 409, detail: "runs/run_1 和任务结束时留下的不一样" } });
  fireEvent.click(await screen.findByRole("button", { name: "归档" }));
  fireEvent.click(screen.getByRole("checkbox", { name: /同时删除 1 次运行写出的文件/ }));
  fireEvent.click(screen.getByRole("button", { name: "归档并删除文件" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("runs/run_1 和任务结束时留下的不一样");
  expect(screen.queryByText(/已归档到/)).toBeNull();
});

test("a link to a strategy that is gone says so", async () => {
  open({ path: "/strategy?strategy=gone" });
  expect(await screen.findByText(/没有找到策略 gone/)).toBeInTheDocument();
});
