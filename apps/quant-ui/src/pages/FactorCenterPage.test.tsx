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
  name, alias: null, family: "Alpha101", description: null, formula: null, rises: [], falls: [], codeLocation: "src/quantagent/factors/alpha101.py", state: "unmeasured", fault: null, note: null,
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
  const says = "意见只存档，本身不改变因子的使用。因子要用于选股，须先通过登记过的收益检验：";
  expect(panel).toHaveTextContent(says);
  expect(within(panel).getByRole("link", { name: "看登记过的检验" })).toHaveAttribute("href", "/runs#questions");
  expect(panel).not.toHaveTextContent("现在不能选");
  fireEvent.click(screen.getByRole("button", { name: /没有评估/ }));
  expect(within(await detail()).queryByRole("option", { name: "赞成使用" })).toBeNull();
  expect(await detail()).toHaveTextContent(`现在不能选“赞成使用”：这个因子没有读数。${says}`);
});

test("an approval from before stands with the remark that its reading is no ground any more; other opinions need none", async () => {
  const reviews = [{ id: "r1", action: "approve" as const, note: "IC 稳定", createdAt: "2026-12-01T00:00:00+00:00" }, { id: "r2", action: "reject" as const, note: "太拥挤", createdAt: "2026-12-02T00:00:00+00:00" }];
  const remark = "这个因子现在没有可以引用的读数，这条赞成没有依据。";
  open({ library: MIXED, path: `/factors?factor=${VOID.name}`, reviews });
  const [approved, rejected] = [(await screen.findByText("IC 稳定")).closest("li"), screen.getByText("太拥挤").closest("li")];
  expect(approved).toHaveTextContent(remark);
  expect(rejected).not.toHaveTextContent(remark);
  cleanup();
  open({ reviews });
  expect((await screen.findByText("IC 稳定")).closest("li")).not.toHaveTextContent(remark);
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

const READ = { state: "measured", icir: 0.9, dates: 2333, evaluation: EVALUATION.id } as const;
const DOUBTFUL = factor("alpha012", { ...READ, rankIc: 0.0802, fault: "volume", note: "没有调整成交量，要重新评估。" });
const VOID = factor("alpha042", { ...READ, rankIc: 0.0901, fault: "average_price", note: "均价没有复权，要重新评估。" });
const [first, second, ...without] = LIBRARY.factors;
/** In the order of the server: what can be quoted, what is in doubt, what is void, what has no reading. */
const MIXED: FactorLibrary = { ...LIBRARY, factors: [first, second, DOUBTFUL, VOID, ...without] };

test("readings made with a wrong input stand in groups of their own, and the page says once what their marks mean", async () => {
  open({ library: MIXED });
  const list = within(await screen.findByRole("region", { name: "因子列表" }));
  const said = "4 个读数里 2 个可用。其余的输入有错，要重新评估，不能用来挑选因子。‡ 存疑 1 个：成交量在送转除权日会跳变，没有调整；影响多大没有量过。† 作废 1 个：成交均价没有复权，其他价格都复权了，所以读数不代表因子的定义。";
  const groups = within(list.getByRole("navigation", { name: "评估状态" })).getAllByRole("button");
  expect(groups.map((group) => group.textContent)).toEqual(["读数可用2", "读数存疑1", "读数作废1", "无法计算1", "没有评估1"]);
  for (const [group, names, reading, struck] of [[0, ["alpha040", "alpha002"], "0.0673", null], [1, ["alpha012"], "0.0802 ‡", null], [2, ["alpha042"], "0.0901 †", "true"]] as const) {
    fireEvent.click(groups[group]);
    expect(listed()).toEqual(names);
    expect(screen.getByRole("row", { name: new RegExp(names[0]) })).toHaveTextContent(reading);
    expect(screen.getByRole("row", { name: new RegExp(names[0]) }).getAttribute("data-withdrawn")).toBe(struck);
    expect(document.body.textContent!.split(said)).toHaveLength(2);
  }
  expect(screen.getByRole("row", { name: /alpha042/ }).querySelector('[data-fact="true"]')).toHaveTextContent("2,333"); // days counted, not a result
  fireEvent.change(list.getByRole("searchbox"), { target: { value: "alpha0" } });
  expect(listed()).toEqual(["alpha040", "alpha002", "alpha012", "alpha042", "alpha048"]);
  expect(list.getByText("按 rank IC 的大小排列，不分正负；‡ 和 † 的排在可用的后面")).toBeInTheDocument();
});

test.each([[VOID, "读数作废", "作废，等重新评估", 2], [DOUBTFUL, "读数存疑", "存疑，等重新评估", 0]] as const)(
  "a wrong reading has no meaning and is no ground to approve the factor; only a void one is struck through: $name", async (wrong, label, instead, struck) => {
    open({ library: MIXED, path: `/factors?factor=${wrong.name}` });
    const panel = await detail();
    expect(listed()).toEqual([wrong.name]); // the link opens its group
    expect(panel).toHaveTextContent(`${label}${wrong.note}rank IC${wrong.rankIc}${instead}ICIR0.90${instead}交易日2,333 天`);
    expect(panel).not.toHaveTextContent("收益名次");
    expect(panel.querySelectorAll('[data-withdrawn="true"] :is(.atlas-figure, [data-figure="true"])')).toHaveLength(struck);
    const answers = (): string[] => within(screen.getByRole("combobox", { name: "意见", hidden: true })).getAllByRole("option", { hidden: true }).map((option) => option.textContent ?? "");
    expect(answers()).toEqual(["要修改", "反对使用", "建议停用"]);
    expect(panel).toHaveTextContent(`现在不能选“赞成使用”：这个因子的${label}，不能引用。`);
    fireEvent.click(screen.getByRole("button", { name: /读数可用/ }));
    fireEvent.click(screen.getByRole("button", { name: "alpha040" }));
    expect(await detail()).toHaveTextContent("之后 5 日的收益名次平均越靠前");
    expect((await detail()).querySelector('[data-withdrawn="true"]')).toBeNull();
    expect(answers()).toContain("赞成使用");
  });

test("when no reading can be used the page opens with those there are", async () => {
  open({ library: { ...LIBRARY, factors: [VOID, ...without] } });
  await detail();
  expect(listed()).toEqual(["alpha042"]);
  expect(screen.getByText(/1 个读数里 0 个可用/)).not.toHaveTextContent("存疑");
});

test("without such a reading there is no such group, and an abbreviation leads to what it means", async () => {
  open();
  const list = within(await screen.findByRole("region", { name: "因子列表" }));
  expect(list.queryByRole("button", { name: /读数存疑|读数作废/ })).toBeNull();
  expect(list.queryByText(/个可用/)).toBeNull();
  expect(list.getByRole("link", { name: "rank IC" })).toHaveAttribute("href", "/help#rank-ic");
});
