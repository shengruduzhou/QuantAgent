import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { FusionCandidate, FusionOptions, FusionSearch, FusionSearchDetail, JobSummary } from "../../api/types";
import { JOB } from "../../test/run";
import { FusionPage } from "./FusionPage";

const charts = vi.hoisted(() => ({ options: new Map<string, Record<string, unknown>>(), click: new Map<string, (point: unknown) => void>() }));
vi.mock("../../components/EChart", () => ({
  EChart: ({ ariaLabel = "", option, onClick }: { ariaLabel?: string; option: Record<string, unknown>; onClick?: (point: unknown) => void }) => {
    const kind = ariaLabel.startsWith("样本外净值") ? "curves" : "frontier";
    charts.options.set(kind, option);
    if (onClick) charts.click.set(kind, onClick);
    return <div role="img" aria-label={ariaLabel} />;
  },
}));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const OPTIONS: FusionOptions = {
  panelPath: "runtime/data/gold/full_universe_r29/dataset.parquet", labelsPath: "runtime/data/gold/full_universe_r29/labels.parquet", sourcePath: "m",
  factors: [{ name: "ret_5d", label: "5 日涨跌幅" }, { name: "vol_20d", label: "20 日波动率" }, { name: "gap_open", label: "开盘跳空" }],
  horizons: [1, 5, 20], start: "2016-01-04", end: "2026-07-23", quarantinedFrom: "2025-09-01", rows: 10_561_245, symbols: 5790,
  roundTripCostBps: 32, roundTripCostBpsNow: 27, priorTrials: 147,
};

const SEARCH: FusionSearch = {
  id: "search_1", path: "runtime/reports/fusion/search_1", generatedAt: "2026-12-01T00:00:00+00:00", standing: "unverified", standingReasons: ["没有测量：SPA 检验 p 值"],
  evaluation: { start: "2018-01-02", end: "2025-08-12" }, horizonDays: 5, topK: 30, nTrials: 15, headline: "融合跑赢了最好的单因子",
  preferred: { id: "ic_weighted", label: "IC 加权", isControl: false, excessReturn: 0.14 },
};

const candidate = (id: string, label: string, scheme: string, excessReturn: number, change: Partial<FusionCandidate> = {}): FusionCandidate => ({
  id, label, scheme, isControl: scheme !== "ic_weighted", onFrontier: false, weights: { ret_5d: -0.7, vol_20d: 0.3 },
  metrics: { observations: 120, annualReturn: 0.19, excessReturn, maxDrawdown: 0.11, sharpe: 1.1, averageTurnover: 0.5, robustness: 0.68 },
  robustnessBreakdown: { foldConsistency: 0.7, overfittingResistance: 0.82, deflatedSharpeProbability: null, regimeConsistency: 0.66 },
  folds: [{ foldIndex: 0, trainStart: "2016-01-04", trainEnd: "2017-12-20", testStart: "2018-01-02", testEnd: "2019-12-31", weights: { ret_5d: -0.6, vol_20d: 0.4 }, metrics: { excessReturn: 0.05, maxDrawdown: 0.09 } }],
  ...change,
});

const DETAIL: FusionSearchDetail = {
  ...SEARCH,
  acceptance: { passedCount: 1, totalCount: 2, gates: [
    { name: "pbo", label: "过拟合概率（PBO）", outcome: "passed", measured: "0.180", requirement: "不超过 0.25" },
    { name: "spa_p_value", label: "SPA 检验 p 值", outcome: "unmeasured", measured: "没有测量", requirement: "不超过 0.05" },
  ] },
  caveats: ["基准是股票池等权，不是指数。"], trials: { run: 15, prior: 147, cumulative: 162 }, transactionCostBps: 32, benchmark: "universe_equal_weight",
  preference: { excessReturn: 0.4, annualReturn: 0.2, maxDrawdown: 0.25, robustness: 0.15 },
  factors: OPTIONS.factors.slice(0, 2),
  candidates: [
    candidate("ic_weighted", "IC 加权", "ic_weighted", 0.14, { onFrontier: true }),
    candidate("single_ret_5d", "单因子：5 日涨跌幅", "single_factor", 0.06),
    candidate("equal", "等权基线", "equal", 0.04),
    candidate("single_vol_20d", "单因子：20 日波动率", "single_factor", 0.02),
    candidate("random_00", "随机对照 #1", "random_simplex", -0.02),
  ],
};

interface Scenario { searches?: FusionSearch[]; detail?: FusionSearchDetail; options?: FusionOptions | null; jobs?: JobSummary[]; path?: string; refuse?: string }

function open({ searches = [SEARCH], detail = DETAIL, options = OPTIONS, jobs = [], path = "/fusion", refuse }: Scenario = {}): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (init?.method === "POST" && refuse) return new Response(JSON.stringify({ detail: refuse }), { status: 422, headers: { "Content-Type": "application/json" } });
    const data = init?.method === "POST" ? { ...JOB, type: "fusion-search" }
      : url.includes("/nav") ? { dates: ["2018-01-02", "2018-01-03"], series: { ic_weighted: [1, 1.1], equal: [1, 1.02], single_ret_5d: [1, 1.05], random_00: [1, 0.99] } }
        : url.includes("/fusion/options") ? options
          : url.includes("/fusion/runs/") ? detail
            : url.includes("/fusion/runs") ? searches : jobs;
    const issues = data === null ? [{ code: "certified_panel_missing", message: "没有认证的训练面板，不能启动搜索。", recoverable: true }] : [];
    return new Response(JSON.stringify({ status: data ? "ready" : "empty", data, issues }), { headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("EventSource", class { addEventListener(): void {} close(): void {} });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}><FusionPage /></MemoryRouter>
    </QueryClientProvider>,
  );
  return fetchMock;
}

const launched = (fetchMock: ReturnType<typeof vi.fn>): { commandId: string; parameters: Record<string, unknown> } => {
  const [, init] = fetchMock.mock.calls.find(([, request]) => (request as RequestInit)?.method === "POST")!;
  return JSON.parse(String((init as RequestInit).body));
};
const names = (): (string | null)[] => screen.getAllByRole("row").filter((row) => row.hasAttribute("aria-selected")).map((row) => within(row).queryAllByRole("button")[0]?.textContent);

test("the conclusion says what was not measured, and every trial is counted", async () => {
  open();
  const verdict = await screen.findByRole("region", { name: "结论" });
  expect(verdict).toHaveTextContent("融合跑赢了最好的单因子");
  expect(verdict).toHaveTextContent("没有测量：SPA 检验 p 值");
  expect(verdict).toHaveTextContent("15同类研究累计 162 次");
  expect(verdict).toHaveTextContent("超额 40%，年化 20%，回撤 25%，稳健 15%");
  const spa = within(screen.getByRole("table", { name: "研究检查" })).getByRole("row", { name: /SPA/ });
  expect(within(spa).queryByText("通过")).toBeNull();
  expect(screen.getByRole("region", { name: "读数时注意" })).toHaveTextContent("不是指数");
});

test("a factor's name from a file is shown as text in the chart, not read as HTML", async () => {
  open();
  await screen.findByRole("img", { name: /年化超额与最大回撤/ });
  const { formatter } = charts.options.get("frontier")!.tooltip as { formatter: (point: unknown) => HTMLElement };
  const tooltip = formatter({ name: "单因子：<img src=x onerror=alert(1)>", value: [0.1, 0.2] });
  expect(tooltip.querySelector("img")).toBeNull();
  expect(tooltip.textContent).toBe("单因子：<img src=x onerror=alert(1)>年化超额 20.00%最大回撤 10.00%");
});

test("the short list keeps the frontier and the two controls that matter; the rest are one click away", async () => {
  open();
  await screen.findByRole("table", { name: "方案" });
  expect(names().slice(1)).toEqual(["IC 加权", "单因子：5 日涨跌幅", "等权基线"]);
  fireEvent.click(screen.getByRole("button", { name: "显示全部 5 个方案" }));
  expect(names()).toContain("随机对照 #1");
});

test("curves compare the chosen scheme with equal weights and the best single factor, whatever is picked", async () => {
  const fetchMock = open();
  await screen.findByRole("img", { name: /样本外净值：IC 加权、等权基线、最好的单因子：5 日涨跌幅/ });
  const colours = (): string[] => (charts.options.get("curves")!.series as { itemStyle: { color: string } }[]).map(({ itemStyle }) => itemStyle.color);
  const [, equal, single] = colours();
  charts.click.get("frontier")!({ data: { id: "random_00" } });
  await screen.findByRole("img", { name: /样本外净值：随机对照 #1、等权基线、最好的单因子/ });
  expect(colours().slice(1)).toEqual([equal, single]);
  expect(fetchMock.mock.calls.map(([url]) => decodeURIComponent(String(url))).some((url) => url.endsWith("candidates=random_00,equal,single_ret_5d"))).toBe(true);
  expect(screen.getByRole("region", { name: "方案详情" })).toHaveTextContent("对照方案，不读训练段");
});

test("a scheme without out-of-sample observations shows no numbers", async () => {
  const empty = candidate("random_00", "随机对照 #1", "random_simplex", 0, { onFrontier: true, metrics: { ...DETAIL.candidates[0].metrics, observations: 0, excessReturn: 0 } });
  open({ detail: { ...DETAIL, candidates: [...DETAIL.candidates.slice(0, 3), empty] } });
  const row = within(await screen.findByRole("table", { name: "方案" })).getByRole("row", { name: /随机对照/ });
  expect(row).toHaveTextContent("没有样本外结果");
  expect(row).not.toHaveTextContent("0.00%");
});

test("a withdrawn search appears only on request, struck through and under its notice", async () => {
  const withdrawn = { standing: "withdrawn" as const, standingReasons: ["评估窗口与隔离窗重叠"] };
  open({ searches: [{ ...SEARCH, ...withdrawn }], detail: { ...DETAIL, ...withdrawn } });
  expect(await screen.findByText(/现有 1 次搜索全部作废/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "显示作废 1" }));
  expect(await screen.findByRole("note")).toHaveTextContent("评估窗口与隔离窗重叠");
  expect(await screen.findByRole("region", { name: "方案对比" })).toHaveAttribute("data-withdrawn", "true");
});

test("a link to a search that does not exist says so instead of showing another one silently", async () => {
  open({ path: "/fusion?run=gone" });
  expect(await screen.findByText(/链接指定的搜索 gone 不存在。下面是 search_1。/)).toBeInTheDocument();
});

test("a launch sends one consistent horizon, its own directory and no trial count", async () => {
  vi.useFakeTimers({ toFake: ["Date"], now: new Date("2026-12-23T02:15:30Z") });
  const fetchMock = open({ searches: [] });
  expect(await screen.findByText(/还没有做过融合搜索/)).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("持有周期"), { target: { value: "20" } });
  fireEvent.click(screen.getByLabelText("开盘跳空"));
  const panel = screen.getByRole("region", { name: "启动" });
  expect(panel).toHaveTextContent("15 个4 种拟合权重，1 个等权，8 个随机权重，2 个单因子");
  expect(panel).toHaveTextContent("147 次，加上这次 162 次");
  fireEvent.click(screen.getByRole("button", { name: "启动搜索" }));
  await waitFor(() => expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/jobs/fusion-search"))).toBe(true));
  const { commandId, parameters } = launched(fetchMock);
  expect(commandId).toBe("search-factor-fusion");
  expect(parameters).toEqual({
    factor_panel_path: OPTIONS.panelPath, forward_returns_path: OPTIONS.labelsPath, horizon_days: 20, forward_column: "forward_return_20d",
    factor_names: "ret_5d,vol_20d", single_factor_baselines: 2, random_controls: 8, include_genetic: true, top_k: 30, n_folds: 4,
    transaction_cost_bps: 32, output_dir: "runtime/reports/fusion/search_20261223-101530",
  });
});

test("no search starts while a field holds a number that does not count", async () => {
  const fetchMock = open({ searches: [] });
  const field = await screen.findByLabelText("持仓数");
  fireEvent.change(field, { target: { value: "5000" } });
  fireEvent.blur(field);
  fireEvent.click(screen.getByRole("button", { name: "启动搜索" }));
  expect(field).toHaveFocus();
  await act(async () => { await new Promise((done) => setTimeout(done, 20)); }); // a request would have left by now
  expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/jobs/fusion-search"))).toBe(false);
});

test("nothing can be launched without two factors or without a readable trial count", async () => {
  open({ searches: [], options: { ...OPTIONS, priorTrials: null } });
  expect(await screen.findByText(/试验台账校验不过/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "启动搜索" })).toBeDisabled();
  cleanup();
  open({ searches: [] });
  fireEvent.click(await screen.findByRole("button", { name: "全部取消" }));
  expect(screen.getByText("至少选 2 个因子。")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "启动搜索" })).toBeDisabled();
});

test("without a certified panel the page explains why it cannot launch", async () => {
  open({ searches: [], options: null });
  expect(await screen.findByText("没有认证的训练面板，不能启动搜索。")).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "启动搜索" })).toBeNull();
});

test("a refused launch shows the reason from the server", async () => {
  open({ searches: [], refuse: "output_dir is outside the runtime" });
  fireEvent.click(await screen.findByRole("button", { name: "启动搜索" }));
  expect(await screen.findByText("output_dir is outside the runtime")).toBeInTheDocument();
});

test("a running search blocks a second one, and a failed one leaves its reason", async () => {
  open({ searches: [], jobs: [{ ...JOB, type: "fusion-search", status: "running" }] });
  expect(await screen.findByText("已有一个搜索在运行。")).toBeInTheDocument();
  expect(screen.getByRole("region", { name: "进度" })).toBeInTheDocument();
  cleanup();
  const failure = { code: "out_of_memory", title: "内存不够", remediation: "减少因子后重试", detail: "MemoryError", exitCode: 137, logTail: [], retryable: true };
  open({ searches: [], jobs: [{ ...JOB, type: "fusion-search", status: "failed", finishedAt: new Date().toISOString(), failure }] });
  expect(await screen.findByRole("region", { name: "失败原因" })).toHaveTextContent("内存不够");
  expect(await screen.findByRole("button", { name: "启动搜索" })).toBeEnabled();
});
