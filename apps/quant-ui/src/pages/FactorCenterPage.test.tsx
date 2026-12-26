import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { Factor, FactorDiscovery, FactorLibrary, FactorReview, JobSummary } from "../api/types";
import { farBelow } from "../test/farBelow";
import { JOB } from "../test/run";
import { FactorCenterPage } from "./FactorCenterPage";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const EVALUATION = {
  id: "runtime/reports/factor_evaluation/r29", sourcePath: "runtime/reports/factor_evaluation/r29/factor_summary.csv", evaluatedAt: "2026-10-03T23:56:23+00:00",
  horizonDays: 5, dataset: "runtime/data/gold/full_universe_r29/dataset.parquet",
};

const factor = (name: string, change: Partial<Factor> = {}): Factor => ({
  name, alias: null, family: "Alpha101", description: null, formula: null, rises: [], falls: [], codeLocation: "src/quantagent/factors/alpha101.py", state: "unmeasured", note: null,
  rankIc: null, icir: null, dates: 0, evaluation: null, ...change,
});

const LIBRARY: FactorLibrary = {
  factors: [
    factor("alpha040", { state: "measured", rankIc: 0.0673, icir: 0.69, dates: 2333, evaluation: EVALUATION.id, description: "Negative volatility rank",
      formula: "-rank(std(high, 10)) * corr(high, volume, 10)", rises: ["成交量与 20 日均量之比"], falls: ["最高价与成交量（排名）的 10 日相关（波动越大，影响越大）"] }),
    factor("alpha002", { state: "measured", rankIc: -0.05, icir: -0.4, dates: 2333, evaluation: EVALUATION.id }),
    factor("alpha048", { state: "not_computable", note: "公式要用行业分类或市值，还没有接入", evaluation: EVALUATION.id }),
    factor("cicc_mmt_ret_1d", { family: "中金量价", alias: "alpha102" }),
  ],
  evaluations: [EVALUATION], unused: [], caveats: ["这是初筛，不是入选。"],
  discovery: {
    marketPanelPath: "runtime/data/gold/full_universe_r29/adjusted_market_panel.parquet", labelsPath: "runtime/data/gold/full_universe_r29/labels.parquet",
    horizons: [1, 5, 20], start: "2016-01-04", quarantinedFrom: "2025-09-01", rows: 10_561_245, symbols: 5790, priorTrials: 153,
  },
};

const DISCOVERY: FactorDiscovery = {
  id: "job_1", path: "runtime/reports/factor_discovery/run_1", finishedAt: "2026-12-23T01:00:00+00:00", standing: "unverified", standingReasons: ["还没有独立确认"],
  horizonDays: 5, modelRounds: null, cumulativeTrials: 165,
  candidates: [
    { name: "rd_a", formula: "Rank(C_t / C_{t-5})", description: null, accepted: true, trainRankIc: 0.03, validationRankIc: 0.02, reason: "过了全部门槛" },
    { name: "rd_b", formula: "Rank(V_t)", description: null, accepted: false, trainRankIc: null, validationRankIc: null, reason: "有效值太少" },
  ],
};

interface Scenario { library?: FactorLibrary; discoveries?: FactorDiscovery[]; jobs?: JobSummary[]; reviews?: FactorReview[]; path?: string }

function open({ library = LIBRARY, discoveries = [], jobs = [], reviews = [], path = "/factors" }: Scenario = {}): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const data = init?.method === "POST" ? { ...JOB, type: "factor-discovery" }
      : url.includes("/reviews") ? reviews
        : url.includes("/factors/discoveries") ? discoveries
          : url.includes("/factors") ? library : jobs;
    return new Response(JSON.stringify({ status: "ready", data, issues: [] }), { headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("EventSource", class { addEventListener(): void {} close(): void {} });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}><main className="pane" style={{ overflowY: "auto" }}><FactorCenterPage /></main></MemoryRouter>
    </QueryClientProvider>,
  );
  return fetchMock;
}

const detail = (): Promise<HTMLElement> => screen.findByRole("complementary", { name: "选中的因子" });
const listed = (): (string | null)[] => within(screen.getByRole("table", { name: "因子" })).getAllByRole("rowheader").map((cell) => cell.textContent);
const posted = (fetchMock: ReturnType<typeof vi.fn>): Record<string, unknown> => {
  const [, init] = fetchMock.mock.calls.find(([, request]) => (request as RequestInit)?.method === "POST")!;
  return JSON.parse(String((init as RequestInit).body)) as Record<string, unknown>;
};

test("measured factors come first, with their sign explained and their file named", async () => {
  open();
  const panel = await detail();
  expect(listed()).toEqual(["alpha040", "alpha002"]);
  expect(panel).toHaveTextContent("0.0673");
  expect(panel).toHaveTextContent("之后 5 日的收益名次平均越靠前");
  expect(panel).toHaveTextContent(EVALUATION.sourcePath);
  expect(screen.getByRole("region", { name: "读数时注意" })).toHaveTextContent("不是入选");
  fireEvent.click(screen.getByRole("button", { name: "alpha002" }));
  expect(await detail()).toHaveTextContent("要反着用");
});

test("a pressed factor comes into view with the focus; a page that opens with one stays at its top", async () => {
  farBelow(["factor"]);
  open({ path: "/factors?factor=alpha002" });
  await detail();
  expect(document.body).toHaveFocus();
  fireEvent.click(screen.getByRole("button", { name: "alpha040" }));
  expect(await detail()).toHaveTextContent("Negative volatility rank");
  expect(await detail()).toHaveFocus();
  expect(document.querySelector(".pane")!.scrollTop).toBeGreaterThan(1_900);
});

test("a pressed discovery run comes into view with the focus", async () => {
  farBelow(["chosen"]);
  open({ discoveries: [DISCOVERY, { ...DISCOVERY, id: "job_2", path: "runtime/reports/factor_discovery/run_2" }] });
  fireEvent.click(await screen.findByRole("button", { name: "run_2" }));
  await waitFor(() => expect(screen.getByRole("group", { name: "选中的结果" })).toHaveFocus());
});

test("a factor says what a high value means, and shows its formula; one nobody explained claims nothing", async () => {
  open();
  const lines = within((await within(await detail()).findByText("因子值越高，表示")).nextElementSibling as HTMLElement).getAllByRole("listitem");
  expect(lines.map((line) => line.textContent)).toEqual(["最高价与成交量（排名）的 10 日相关越低（波动越大，影响越大）", "成交量与 20 日均量之比越高"]);
  expect(await detail()).toHaveTextContent("-rank(std(high, 10)) * corr(high, volume, 10)");
  fireEvent.click(screen.getByRole("button", { name: "alpha002" }));
  expect(await detail()).toHaveTextContent("没有文字说明，看代码");
  expect(await detail()).not.toHaveTextContent("因子值越高，表示");
});

test("a factor without a reading shows why, never a number", async () => {
  open();
  await detail();
  fireEvent.click(screen.getByRole("button", { name: /无法计算\s*1/ }));
  expect(listed()).toEqual(["alpha048"]);
  expect(await detail()).toHaveTextContent("还没有接入");
  fireEvent.click(screen.getByRole("button", { name: /没有评估\s*1/ }));
  const panel = await detail();
  expect(panel).toHaveTextContent("不能判断它有没有用");
  expect(panel).not.toHaveTextContent("0.0000");
});

test("a link may use either name of a formula and opens its group", async () => {
  open({ path: "/factors?factor=alpha102" });
  expect(within(await detail()).getByRole("heading")).toHaveTextContent("cicc_mmt_ret_1d");
  expect(listed()).toEqual(["cicc_mmt_ret_1d"]);
});

test("a dead link says so; a search looks through every group", async () => {
  open({ path: "/factors?factor=nope" });
  expect(await screen.findByText(/没有叫 nope 的因子/)).toBeInTheDocument();
  fireEvent.change(screen.getByRole("searchbox", { name: "查找因子" }), { target: { value: "ALPHA102" } });
  expect(listed()).toEqual(["cicc_mmt_ret_1d"]);
  fireEvent.change(screen.getByRole("searchbox", { name: "查找因子" }), { target: { value: "zzz" } });
  expect(screen.getByText("没有匹配的因子。")).toBeInTheDocument();
});

test("without a usable evaluation the page says so and names what it refused", async () => {
  const factors = LIBRARY.factors.map((item) => ({ ...item, state: "unmeasured" as const, rankIc: null, icir: null, dates: 0, evaluation: null }));
  open({ library: { ...LIBRARY, factors, evaluations: [], caveats: [], unused: [{ path: "runtime/reports/factor_evaluation/old", reason: "评估早于当前认证的面板" }] } });
  expect(await screen.findByText("没有可以引用的因子评估")).toBeInTheDocument();
  expect(screen.getByText("评估早于当前认证的面板")).toBeInTheDocument();
  expect(listed()).toHaveLength(4);
});

test("an opinion can only approve a factor that was measured", async () => {
  const fetchMock = open({ reviews: [{ id: "r1", action: "reject", note: "和 alpha002 重复", createdAt: "2026-12-01T00:00:00+00:00" }] });
  const panel = await detail();
  expect(await within(panel).findByText("和 alpha002 重复")).toBeInTheDocument();
  expect(within(panel).getByRole("option", { name: "赞成使用" })).toBeInTheDocument();
  expect(within(panel).getByRole("button", { name: "记录意见" })).toBeDisabled();
  fireEvent.change(within(panel).getByRole("textbox", { name: "理由" }), { target: { value: "先看衰减" } });
  fireEvent.click(within(panel).getByRole("button", { name: "记录意见" }));
  await waitFor(() => expect(posted(fetchMock)).toEqual({ action: "revise", note: "先看衰减" }));
  fireEvent.click(screen.getByRole("button", { name: /没有评估/ }));
  expect(within(await detail()).queryByRole("option", { name: "赞成使用" })).toBeNull();
});

test("the language model and the network need separate consent, and trials are counted", async () => {
  const fetchMock = open();
  const launcher = await screen.findByRole("complementary", { name: "启动因子发现" });
  const start = within(launcher).getByRole("button", { name: "启动因子发现" });
  expect(launcher).toHaveTextContent("加上这次 165 次");
  fireEvent.click(screen.getByRole("checkbox", { name: "让语言模型提出新公式" }));
  expect(launcher).toHaveTextContent("最多 15 个");
  expect(start).toBeDisabled();
  fireEvent.click(screen.getByRole("checkbox", { name: /允许联网/ }));
  fireEvent.click(start);
  await waitFor(() => expect(posted(fetchMock).parameters).toMatchObject({ use_llm: true, allow_network: true, label_column: "forward_return_5d", rounds: 4, min_validation_tstat: 3 }));
  // Consent does not outlive the choice it was given for.
  fireEvent.click(screen.getByRole("checkbox", { name: "让语言模型提出新公式" }));
  fireEvent.click(screen.getByRole("checkbox", { name: "让语言模型提出新公式" }));
  expect(screen.getByRole("checkbox", { name: /允许联网/ })).not.toBeChecked();
});

test("nothing starts while a run is active or the trial ledger is broken", async () => {
  open({ library: { ...LIBRARY, discovery: { ...LIBRARY.discovery!, priorTrials: null } } });
  const start = await screen.findByRole("button", { name: "启动因子发现" });
  expect(start).toBeDisabled();
  expect(screen.getByText(/试验台账校验不过/)).toBeInTheDocument();
  cleanup();
  open({ jobs: [{ ...JOB, type: "factor-discovery", status: "running", terminal: false }] });
  expect(await screen.findByRole("button", { name: "启动因子发现" })).toBeDisabled();
  expect(screen.getByRole("region", { name: "进度" })).toBeInTheDocument();
});

test("a finished run gives each formula its reason and keeps an accepted one a candidate", async () => {
  open({ discoveries: [{ ...DISCOVERY, modelRounds: 0 }] });
  const table = within(await screen.findByRole("table", { name: "候选因子" }));
  expect(table.getByRole("row", { name: /V_t/ })).toHaveTextContent("淘汰：有效值太少没有算出没有算出");
  expect(screen.getByText("试了 2 个公式，入选 1 个")).toBeInTheDocument();
  expect(screen.getByText("还没有独立确认。")).toBeInTheDocument();
  expect(screen.getByText(/它一轮也没有回答/)).toBeInTheDocument();
});

test("a run on other data is hidden until asked for", async () => {
  open({ discoveries: [{ ...DISCOVERY, standing: "withdrawn", standingReasons: ["输入不是当前认证的面板"] }] });
  fireEvent.click(await screen.findByRole("button", { name: "显示作废 1" }));
  expect(await screen.findByRole("note")).toHaveTextContent("输入不是当前认证的面板");
  expect(screen.getByRole("region", { name: "候选因子" })).toHaveAttribute("data-withdrawn", "true");
});

test("a reading that is known to be wrong is never ranked among the others: a group of its own, and last in a search", async () => {
  const wrong = factor("alpha042", { state: "measured", rankIc: 0.0901, icir: 0.9, dates: 2333, evaluation: EVALUATION.id, note: "均价没有复权，要重新评估。" });
  open({ library: { ...LIBRARY, factors: [wrong, ...LIBRARY.factors] }, path: "/factors?factor=alpha042" });
  const list = within(await screen.findByRole("region", { name: "因子列表" }));
  const names = (): Array<string | null> => list.getAllByRole("rowheader").map((cell) => cell.textContent);
  expect(names()).toEqual(["alpha042"]); // the link opens its group
  expect(list.getByText("0.0901 †")).toBeInTheDocument();
  expect(list.getByText("均价没有复权，要重新评估。")).toBeInTheDocument();
  expect(screen.getByRole("complementary", { name: "选中的因子" })).toHaveTextContent("均价没有复权，要重新评估。");
  fireEvent.click(list.getByRole("button", { name: /已评估/ }));
  expect(names()).toEqual(["alpha040", "alpha002"]);
  expect(list.queryByText("均价没有复权，要重新评估。")).toBeNull();
  fireEvent.change(list.getByRole("searchbox"), { target: { value: "alpha04" } });
  expect(names()).toEqual(["alpha040", "alpha048", "alpha042"]);
  expect(list.getByText("† 的因子：均价没有复权，要重新评估。")).toBeInTheDocument();
});

test("a wrong reading is void: struck through, without a meaning, and no ground to approve the factor", async () => {
  const wrong = factor("alpha042", { state: "measured", rankIc: 0.0901, icir: 0.9, dates: 2333, evaluation: EVALUATION.id, note: "均价没有复权，要重新评估。" });
  open({ library: { ...LIBRARY, factors: [wrong, ...LIBRARY.factors] }, path: "/factors?factor=alpha042" });
  const panel = await detail();
  expect(panel).toHaveTextContent("rank IC0.0901作废，等重新评估ICIR0.90作废，等重新评估交易日2,333 天");
  expect(panel).not.toHaveTextContent("收益名次");
  expect(panel.querySelectorAll('[data-withdrawn="true"] :is(.atlas-figure, [data-figure="true"])')).toHaveLength(2);
  const row = screen.getByRole("row", { name: /alpha042/ });
  expect(row).toHaveAttribute("data-withdrawn", "true");
  expect(within(row).getByText("2,333")).toHaveAttribute("data-fact", "true"); // days counted, not a result
  const answers = (): string[] => within(screen.getByRole("combobox", { name: "意见", hidden: true })).getAllByRole("option", { hidden: true }).map((option) => option.textContent ?? "");
  expect(answers()).toEqual(["要修改", "反对使用", "建议停用"]);
  fireEvent.click(screen.getByRole("button", { name: /已评估/ }));
  fireEvent.click(screen.getByRole("button", { name: "alpha040" }));
  expect(await detail()).toHaveTextContent("之后 5 日的收益名次平均越靠前");
  expect((await detail()).querySelector('[data-withdrawn="true"]')).toBeNull();
  expect(answers()).toContain("赞成使用");
});

test("without such a reading there is no such group, and an abbreviation leads to what it means", async () => {
  open();
  const list = within(await screen.findByRole("region", { name: "因子列表" }));
  expect(list.queryByRole("button", { name: /读数要重新评估/ })).toBeNull();
  expect(list.getByRole("link", { name: "rank IC" })).toHaveAttribute("href", "/help#rank-ic");
});
