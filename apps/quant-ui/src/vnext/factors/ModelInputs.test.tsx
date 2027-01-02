import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { ModelInputs, ModelResult } from "../../api/types";
import { FactorCenterPage } from "../../pages/FactorCenterPage";
import { HybridModel } from "../dashboard/Cards";
import { HybridLine } from "../dashboard/HybridLine";
import { INPUTS } from "../../test/modelInputs";
import { REGISTER } from "../../test/register";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const question = { id: "ALPHA_C37", kind: "edge", question: "混合模型能多赚多少？", status: "preparing", result: null, registration: null, backtestId: null };
const Address = (): JSX.Element => <output aria-label="地址">{useLocation().search}</output>;

function open({ inputs = INPUTS, issues = [], status = "preparing", path = "/factors?view=model", result = null, answer = null, excess = undefined, expected = undefined }: { inputs?: ModelInputs; issues?: unknown[]; status?: string; path?: string; result?: ModelResult | null | "never" | "fails"; answer?: string | null; excess?: { point: number; low: number; high: number }; expected?: string } = {}): void {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const data = url.includes("/factors/model-inputs") ? inputs : url.includes("/factors/model-result") ? result : url.includes("/register") ? { ...REGISTER, questions: [{ ...question, status, result: answer, excess, expected }] } : undefined;
    if (data === undefined || data === "never") return new Promise<Response>(() => undefined);
    if (data === "fails") return new Response("{}", { status: 503 });
    return new Response(JSON.stringify({ status: "ready", data, issues: url.includes("model-inputs") ? issues : [] }), { headers: { "Content-Type": "application/json" } });
  }));
  vi.stubGlobal("EventSource", class { addEventListener(): void {} close(): void {} });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}>{path === "/" ? <><HybridLine /><HybridModel /></> : <FactorCenterPage />}<Address /></MemoryRouter>
    </QueryClientProvider>,
  );
}

const items = async (): Promise<HTMLElement> => screen.findByRole("table", { name: "逐项清单" });
const named = (table: HTMLElement): string[] => within(table).getAllByRole("rowheader").map((cell) => cell.textContent ?? "");
const press = (group: string, name: RegExp): void => { fireEvent.click(within(screen.getByRole("navigation", { name: group })).getByRole("button", { name })); };

test("the address names the view, and the view says that nothing has been tested", async () => {
  open();
  expect(await screen.findByText("还没有用任何收益检验过它。本页没有、也不会编出任何业绩数字。")).toBeTruthy();
  expect(screen.getByText("准备中")).toBeTruthy();
  // A group whose table is missing leaves the total unsaid.
  expect(screen.queryByText(/进模型的一共/)).toBeNull();
  press("因子视图", /单因子读数/);
  expect(screen.getByLabelText("地址").textContent).toBe("");
  press("因子视图", /混合模型/);
  expect(screen.getByLabelText("地址").textContent).toBe("?view=model");
});

test("once the register has a verdict the page no longer says that nothing was tested", async () => {
  open({ status: "inconclusive" });
  // The register has a verdict and no run is published: no figure, and the command that publishes it.
  expect(await screen.findByText("结论已经定了，数字还没有发布到工作台。")).toBeTruthy();
  expect(screen.getByText("python scripts/publish_registered_run.py ALPHA_C37")).toBeTruthy();
});

test("the groups show their columns and the state of their tables, unknown as unknown", async () => {
  open();
  const groups = await screen.findByRole("table", { name: "六组信息" });
  const row = (name: RegExp): string => within(groups).getByRole("row", { name }).textContent ?? "";
  expect(row(/公司财报/)).toContain("59");
  expect(row(/公司财报/)).toContain("已建成，最后的核对还没做完");
  expect(row(/公司财报/)).toContain("数据到 2025-08-29");
  expect(row(/公司财报/)).toContain("2009 到 2013 年的公告还在补充中。");
  expect(row(/市场状态/)).toContain("覆盖太少、不进模型的列：换手率均值");
  expect(row(/市场状态/)).toContain("没通过核对、不用的财报年份：2010");
  expect(row(/日内成交/)).toContain("未知");
  expect(row(/日内成交/)).toContain("文件、说明和核对结果不是同一版，不算数");
  expect(row(/资金、持有人、公告/)).toContain("还有检查没做");
  expect(row(/资金、持有人、公告/)).toContain("正在建");
  expect(row(/公开研究里/)).toContain("尚未建成");
  expect(within(screen.getByRole("table", { name: "四种学习方法" })).getAllByRole("cell", { name: "四分之一" })).toHaveLength(4);
});

test("filters narrow the list and the count follows them", async () => {
  open();
  expect(named(await items())).toHaveLength(7);
  const count = (): string => screen.getByRole("status", { name: "筛选结果" }).textContent ?? "";
  expect(count()).toBe("显示 7 项：进模型 3 项（5 列），并入另一项 2 项，不进模型 2 项。");
  press("按进不进模型筛选", /不在内/);
  expect(count()).toBe("显示 4 项：进模型 0 项（0 列），并入另一项 2 项，不进模型 2 项。");
  expect((await items()).textContent).toContain("和第一份目录 B.1.1.1 是同一列。");
  press("按进不进模型筛选", /进和不进/);
  press("按目录筛选", /第二份目录/);
  // The second list is two sources: both are shown under it.
  expect(named(await items())).toEqual(["市值", "现金持有", "换手率均值", "长期增长"]);
  press("按目录筛选", /全部目录/);
  fireEvent.change(screen.getByRole("searchbox", { name: "查找指标" }), { target: { value: "alpha002" } });
  expect(named(await items())).toEqual(["Alpha101这一套里用了 2 个，各算一列在单因子读数里看"]);
  expect(within(await items()).getByRole("link", { name: "alpha002" }).getAttribute("href")).toBe("/factors?factor=alpha002");
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "没有这个" } });
  expect(screen.getByText("没有匹配的项。")).toBeTruthy();
});

test("a group is chosen from the keyboard by its button and the list follows", async () => {
  open();
  const groups = await screen.findByRole("table", { name: "六组信息" });
  const button = within(groups).getByRole("button", { name: /公开研究里/ });
  button.focus();
  expect(document.activeElement).toBe(button);
  fireEvent.click(button);
  expect(button.getAttribute("aria-pressed")).toBe("true");
  expect(named(await items())).toEqual(["公司市值size", "换手率均值turn_20 turn_120"]);
});

test("a file that cannot be read is named and nothing is made up for it", async () => {
  open({ inputs: { ...INPUTS, items: [] }, issues: [{ code: "input_table_unreadable", path: "configs/alpha_c37_catalogue.csv", message: "读不到这个文件" }] });
  expect(await screen.findByText("没有逐项清单")).toBeTruthy();
  expect(screen.getByText("有文件读不到，下面缺的部分写作未知，不是零：").closest(".iw-truth-notice")?.textContent).toContain("alpha_c37_catalogue.csv");
  expect(screen.queryByRole("table", { name: "逐项清单" })).toBeNull();
});

test("the total says what the design takes in and what takes part today, and why not the rest", async () => {
  open({ inputs: { ...INPUTS, count: { designed: 12, in: 5, coverage: 4, unchecked: 0, waiting: 2, verifying: 0, out: 1, unknown: 0 } } });
  expect(await screen.findByText("设计里最多 12 列：3 列来自两份公开目录，9 列是我们自己的。")).toBeTruthy();
  expect(screen.getByText("按现在的文件，5 列参加。").closest("p")!.textContent).toBe("按现在的文件，5 列参加。 另外：4 列因为有数的股票×交易日太少退出；2 列在等数据核对；1 列本轮不用。");
});

test("an item that goes in by design but not today says why, and is not counted as in", async () => {
  const [size, turnover, ...rest] = INPUTS.items;
  const out = { ...rest[rest.length - 1], id: "own:industry_attention", titleZh: "新闻关注", columns: ["industry_attention"], factors: [], now: "out" as const, whyZh: "读法三次没有照事先写好的规则做，按规则停止，这一列不再用。" };
  open({ inputs: { ...INPUTS, items: [{ ...size, now: "coverage", gone: ["size"] }, { ...turnover, gone: ["turn_20"] }, ...rest, out] } });
  const table = await items();
  const row = (words: string): string => within(table).getAllByRole("row").find((one) => one.textContent!.startsWith(words))?.textContent ?? "";
  expect(row("公司市值")).toContain("覆盖不足，不进");
  expect(row("换手率均值turn_20")).toContain("其中 1 列覆盖不足，不进");
  expect(row("新闻关注")).toContain("读法三次没有照事先写好的规则做");
  expect(screen.getByRole("status", { name: "筛选结果" }).textContent).toContain("进模型 2 项（3 列）");
  expect(screen.getByRole("status", { name: "筛选结果" }).textContent).toContain("另有 2 项设计里有、现在不在内。");
  press("按进不进模型筛选", /进模型/);
  expect(named(await items())).toHaveLength(2);
});

test("the tables say how many of their measures take part, in words", async () => {
  const [company] = INPUTS.groups.A!.tables;
  const notices = INPUTS.groups.D!.tables[1];
  open({ inputs: { ...INPUTS, groups: { ...INPUTS.groups,
    A: { columns: 59, taking: 52, tables: [{ ...company, state: "checked", columns: 60, least: 0.6, dropped: ["sue", "turn_20", "turn_120"] }] },
    D: { columns: 30, taking: 25, tables: [notices, { ...INPUTS.groups.D!.tables[0], passedItems: 3, newer: "failed" }] },
  } } });
  const groups = await screen.findByRole("table", { name: "六组信息" });
  const company_ = within(groups).getByRole("row", { name: /公司财报/ }).textContent;
  expect(company_).toContain("现在 52");
  expect(company_).toContain("表里 60 个指标，57 个参加");
  expect(company_).toContain("有数的股票×交易日不到 60%（一只股票一个交易日算一个）、退出的列：sue、换手率均值（2 列）");
  const flows = within(groups).getByRole("row", { name: /资金、持有人、公告/ }).textContent;
  expect(flows).toContain("更新的一版没有通过核对，这里显示的是旧的一版");
  expect(flows).toContain("3 个通过了它们自己的核对");
});

test("no id of a study stands in the text of the page", async () => {
  open();
  await items();
  await screen.findByText("准备中");
  const shown = document.body.cloneNode(true) as HTMLElement;
  shown.querySelectorAll("details, output").forEach((fold) => fold.remove());
  expect(shown.textContent).not.toMatch(/ALPHA_|FUND_/);
});

test("a search word finds what is not named so, and says when the model reads nothing of it", async () => {
  open();
  await items();
  const search = (value: string): void => { fireEvent.change(screen.getByRole("searchbox"), { target: { value } }); };
  search("小市值");
  expect(named(await items())).toEqual(["公司市值size"]);
  // A short Latin word is not found inside a longer one.
  search("PE");
  expect(named(await items())).toEqual(["公司市值size"]);
  search("北向");
  expect(screen.getByText("北向资金模型不读。")).toBeTruthy();
});

test("the audited formula ends where its notes begin, and its signs are said", async () => {
  open();
  const row = within(await items()).getByRole("row", { name: /公司市值/ });
  expect(row.querySelector(".atlas-command code")?.textContent).toBe("size = ln(raw close x total shares)");
  expect(row.textContent).toContain("市值：当天不复权收盘价乘总股本");
  expect(within(row).getByText("更多说明（审计过的英文原文）")).toBeTruthy();
});

test("the progress line says in one sentence how far the work is and leads to the line of the register", async () => {
  open();
  const line = (await screen.findByText("进度：")).closest("p")!;
  await screen.findByText("准备中");
  expect(line.textContent).toContain("数据表 7 张：2 张通过了自己的检查，5 张还没有；模型程序还不在这份代码里；还没有用任何收益检验过。");
  expect(within(line).getByRole("link").getAttribute("href")).toBe("/runs?question=ALPHA_C37#ALPHA_C37");
});

test("the sentence itself is searched, and every paper link keeps to itself", async () => {
  open();
  await items();
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "每天换手多少" } });
  expect(named(await items())).toEqual(["换手率均值turn_20 turn_120"]);
  const links = within(await items()).getAllByRole("link").filter((link) => link.getAttribute("href")!.startsWith("http"));
  expect(links.length).toBeGreaterThan(0);
  for (const link of links) expect([link.getAttribute("target"), link.getAttribute("rel")]).toEqual(["_blank", "noreferrer"]);
});

test("the linear model reads the five groups of stocks and not the states of the market", async () => {
  open();
  const learners = await screen.findByRole("table", { name: "四种学习方法" });
  expect(within(learners).getByRole("row", { name: /岭回归/ }).textContent).toContain("A 到 E 组");
  expect(within(learners).getByRole("row", { name: /LightGBM/ }).textContent).toContain("A 到 F 组");
});

test("a study that did not run is no verdict", async () => {
  open({ status: "blocked" });
  expect(await screen.findByText("检验没有跑完或没有跑成，没有结论，也没有任何数字。")).toBeTruthy();
});

test("the start page says in three lines how far the model is and leads to its inputs", async () => {
  open({ path: "/" });
  expect(await screen.findByText("还没有用任何收益检验过")).toBeTruthy();
  expect(screen.getByText("数据表 7 张：2 张通过了自己的检查，5 张还没有")).toBeTruthy();
  expect(screen.getByText("模型程序还不在这份代码里")).toBeTruthy();
  expect(screen.getByRole("link", { name: "输入与结果" }).getAttribute("href")).toBe("/factors?view=model");
});

test("the library says exactly what its one check shows, and a table being read is no passed table", async () => {
  const [library] = INPUTS.groups.E!.tables;
  open({ inputs: { ...INPUTS, groups: { ...INPUTS.groups, E: { columns: 2, taking: 0, tables: [{ ...library, state: "cutChecked", proofDays: 4, proofFactors: 158 }] },
    B: { columns: 3, taking: 0, tables: [{ ...INPUTS.groups.B!.tables[0], state: "verifying" }] } } } });
  const groups = await screen.findByRole("table", { name: "六组信息" });
  expect(within(groups).getByRole("row", { name: /自己的因子/ }).textContent).toContain("抽查了 4 天：158 个因子重算后和存档逐位相同。只说明没有偷看未来");
  expect(within(groups).getByRole("row", { name: /公开研究里/ }).textContent).toContain("正在核对文件指纹");
});

test("the top line keeps the sampled table apart from the passed ones", async () => {
  open({ inputs: { ...INPUTS, progress: { noticeOut: 0, unused: 0, ready: 4, sampled: 1, open: 3, program: true, settings: false } } });
  const line = (await screen.findByText("进度：")).closest("p")!;
  expect(line.textContent).toContain("数据表 8 张：4 张通过了自己的检查，1 张只抽查过是否用到未来，3 张还没有");
  expect(line.textContent).toContain("开始检验前还差：用人造数据做最后一次定参、预演和登记");
});

test("the evening news is marked where its group is described, and an empty group F where it is read", async () => {
  const news = { ...INPUTS.items[INPUTS.items.length - 1], id: "own:industry_attention", columns: ["industry_attention"], factors: [], now: "out" as const };
  open({ inputs: { ...INPUTS, items: [...INPUTS.items, news], groups: { ...INPUTS.groups, F: { columns: 6, taking: 0, tables: [] } } } });
  const groups = await screen.findByRole("table", { name: "六组信息" });
  expect(within(groups).getByRole("row", { name: /资金、持有人、公告/ }).textContent).toContain("现在不再使用");
  expect(within(screen.getByRole("table", { name: "四种学习方法" })).getByRole("row", { name: /LightGBM/ }).textContent).toContain("F 组现在没有列参加");
});

test("a link at the top takes the keyboard to the list, and a measure left out names what goes in instead", async () => {
  const [size, ...rest] = INPUTS.items;
  open({ inputs: { ...INPUTS, items: [{ ...size, now: "coverage", gone: ["size"], code: "sue", instead: ["进的是另一项。", "Another goes in."] }, ...rest] } });
  const table = await items();
  expect(table.textContent).toContain("进的是另一项。");
  expect(table.textContent).toContain("B.1.1.1 · sue");
  fireEvent.click(screen.getByRole("button", { name: "跳到逐项清单" }));
  expect(document.activeElement).toBe(screen.getByRole("searchbox"));
});

test("the signs of a formula are said in Chinese", async () => {
  const [size, ...rest] = INPUTS.items;
  open({ inputs: { ...INPUTS, items: [{ ...size, formula: "turn_k = mean of turnover_d over the usable days || turnover_d = raw volume_d / listed A shares_d" }, ...rest] } });
  const text = (await items()).textContent;
  for (const said of ["当天换手率：成交股数除以流通 A 股", "当天成交股数", "窗口有几个交易日", "有数可用的交易日"]) expect(text).toContain(said);
});

test("columns whose files are being checked are counted apart", async () => {
  open({ inputs: { ...INPUTS, count: { designed: 12, in: 5, coverage: 0, unchecked: 0, waiting: 0, verifying: 7, out: 0, unknown: 0 } } });
  expect(await screen.findByText("有多少列参加：核对中。有数据文件还在核对指纹，核对完再给数。")).toBeTruthy();
  expect(document.body.textContent).not.toContain("5 列参加");
});

test("notice items that are out leave nothing waiting: two sentences at the table, their reason in the list", async () => {
  const notices = { ...INPUTS.groups.D!.tables[1], state: "noticesFail" as const };
  const [size, ...rest] = INPUTS.items;
  open({ inputs: { ...INPUTS, count: { designed: 12, in: 5, coverage: 0, unchecked: 0, waiting: 0, verifying: 0, out: 4, unknown: 0 },
    items: [{ ...size, now: "out", whyZh: "事先的规则去掉了它。", whyEn: "The rule dropped it." }, ...rest],
    progress: { ...INPUTS.progress, program: true, settings: false, ready: 5, sampled: 1, open: 1, unused: 1, noticeOut: 4 },
    groups: { ...INPUTS.groups, D: { columns: 30, taking: 25, tables: [notices] } } } });
  const line = (await screen.findByText("进度：")).closest("p")!.textContent!;
  expect(line).toContain("数据表 8 张：5 张通过了自己的检查，1 张只抽查过是否用到未来，1 张没有通过、本轮不用，1 张还没有");
  expect(line).not.toContain("公告");
  const row = within(screen.getByRole("table", { name: "六组信息" })).getByRole("row", { name: /资金、持有人、公告/ }).textContent;
  for (const said of ["本轮研究不用", "4 项公告指标本轮不用", "只是写法不同", "两个互不相通的模型", "不事后放宽"]) expect(row).toContain(said);
  for (const gone of ["核对没有通过", "还没做", "并没有发现表里缺公告"]) expect(row).not.toContain(gone);
  expect((await items()).textContent).toContain("事先的规则去掉了它。");
});

test("the sentences about the notice table stand only beside a table whose checks failed", async () => {
  const notices = { ...INPUTS.groups.D!.tables[1], state: "unreadable" as const };
  open({ inputs: { ...INPUTS, progress: { ...INPUTS.progress, noticeOut: 4 }, groups: { ...INPUTS.groups, D: { columns: 30, taking: 25, tables: [notices] } } } });
  const row = within(await screen.findByRole("table", { name: "六组信息" })).getByRole("row", { name: /资金、持有人、公告/ }).textContent;
  for (const said of ["本轮研究不用", "这张表留着", "187"]) expect(row).not.toContain(said);
});

test("a measure whose file is still being checked is neither counted nor called in", async () => {
  const [size] = INPUTS.items;
  open({ inputs: { ...INPUTS, items: [{ ...size, now: "verifying" }] } });
  const table = await items();
  expect(table.textContent).toContain("正在核对文件指纹");
  expect(screen.getByRole("status", { name: "筛选结果" }).textContent).toBe("显示 1 项。进不进模型的项数和列数：核对中。");
});

test("the tables say what stands apart and on what the daily panel stands", async () => {
  open({ inputs: { ...INPUTS, groups: { ...INPUTS.groups,
    A: { columns: 59, taking: 52, tables: [{ ...INPUTS.groups.A!.tables[0], state: "checked", columns: 60, aside: 1, dropped: ["sue"] }] },
    F: { columns: 6, taking: 6, tables: [{ ...INPUTS.groups.F!.tables[0], state: "checked", sameBuild: true }] } } } });
  const groups = await screen.findByRole("table", { name: "六组信息" });
  expect(within(groups).getByRole("row", { name: /公司财报/ }).textContent).toContain("1 个是“最新报告有多旧”");
  expect(within(groups).getByRole("row", { name: /市场状态/ }).textContent).toContain("证书按同一次构建签发，文件指纹与清单相同。");
  expect(within(groups).getByRole("row", { name: /日内成交/ }).textContent).toContain("合计占四分之三的分数");
});

test("a daily panel that fails a condition says which", async () => {
  const panel = { ...INPUTS.groups.F!.tables[0], state: "built" as const, unmet: "build" };
  open({ inputs: { ...INPUTS, groups: { ...INPUTS.groups, F: { columns: 6, taking: 0, tables: [panel] } } } });
  const groups = await screen.findByRole("table", { name: "六组信息" });
  expect(within(groups).getByRole("row", { name: /市场状态/ }).textContent).toContain("证书和文件清单不是同一次构建");
});

/** Made-up figures in the form the server sends: none of them is a result of any study. */
const part = (id: string, point: number, low: number, high: number) => ({ id, point, low, high });
const JUDGED: ModelResult = {
  state: "published", verdict: "EFFECTIVE", inconclusive: false, excess: { point: 7, low: 2, high: 12 }, measure: "每日对数收益之差的平均，乘以 252", least: 3,
  goal: { label: "年化收益至少比对照高 10 个百分点", passed: false, measured: "与对照相差 6.50 个百分点" },
  conditions: [{ id: "lower_end_95_above_0", label: "区间下限高于 0", passed: true, measured: "好" }, { id: "growth_10_above", label: "增长多 10", passed: false, measured: "差得远" },
    ...Array.from({ length: 14 }, (_, at) => ({ id: `c${at}`, label: `条件${at + 1}`, passed: at < 12, measured: at < 12 ? "好" : "差得远" }))],
  contributions: [part("no_company", -2, -4, 0.5), part("no_published", -1, -3, 1), part("no_flows", 0, -2, 2), part("no_own", 1, -1, 3), part("no_nets", 3, 1, 5)],
  lessFirstRound: part("first", 1.5, -0.5, 3.5), whereFrom: null, priceSteps: null, standing: "effective", standingReasons: ["不能投入资金"], trustClass: "searched_validation",
  start: "2019-01-03", end: "2025-08-28", backtestId: "backtest-1", sourcePath: "runtime/research/ALPHA_C37/verdict.json",
  growthGap: 6.5, model: { growth: 0.181, fall: 0.412 }, comparison: { growth: 0.116, fall: 0.468 }, worstYear: { value: 31.4, passed: false },
  limitsKept: true, earlier: [{ title: "因子研究第一轮", said: "EFFECTIVE" }, { title: "因子研究第二轮", said: "GOAL REACHED IN DEVELOPMENT" }, { title: "上午成交的检验", said: "THE MORNING IS WORSE" },
    { title: "按上午重新训练", said: "not run by the rule" }, { title: "甲", said: "SOMETHING NEW" }], lessNewestRound: part("newest", 0.8, -1.2, 2.8),
};

const section = async (result: ModelResult, status = "effective", answer = "有效，但没有全部达标。"): Promise<string> => {
  open({ status, result, answer });
  await screen.findByText("检验区间");
  return screen.getByRole("region", { name: "检验结果" }).textContent!;
};
const ALL_HOLD = JUDGED.state === "published" ? JUDGED.conditions.map((one) => ({ ...one, passed: true, measured: "好" })) : [];
const ALWAYS = ["这不是独立的证实：检验用的这些年份，以前的研究已经用过。", "没有用真钱。", "这五个数只是描述：不改变结论，也不能相加", "逐年检验，但这些年份前面的研究已经用过",
  "此前各次检验的结论：因子研究第一轮：有效；因子研究第二轮：达到目标；上午成交的检验：上午更差；按上午重新训练：按事先的规则没有做；甲：SOMETHING NEW（本页不认识这个词）。", "“有效”指整条区间在 0 以上，但没有达到全部条件。", "守住了。", "比之前最新一轮的模型每年多 0.80 个百分点（95% 区间 −1.20 到 +2.80）。", "2019-01-03 至 2025-08-28"];

test("an effective result is read whole: the goal first, both books, the period, the interval, every part with its interval", async () => {
  const text = await section(JUDGED);
  for (const said of [...ALWAYS, "目标：没有达到。", "达到目标要满足 16 项条件：达到 13 项，没有达到 3 项。", "模型 18.10%，可交易股票的等权组合 11.60%。", "扣除成本后比对照高 6.50 个百分点（这个差没有算区间）。", "目标要求高出 10 个百分点。", "下一步：不冻结、不交易；登记一本只记录的纸面账，从登记之后的日子开始记。", "需要你决定的事会出现在首页的“等你决定”里。",
    "每年 +7 个百分点，95% 区间 +2 到 +12。", "模型 41.20%，等权组合 46.80%。", "31.40%，上限 30%，没有达到", "目标里的 10 个百分点按两个年化增长率之差判断。", "界线 +3", "3 是事先写下的界线：只有下限不高于 0、而且整条区间都在它左边，才能说“不值得做”；点落在哪一边不说明什么。",
    "−4 到 +0.50区间含零：看不出有没有", "+1 到 +5", "收益从哪里来（风格和市值）还没有算出来。", "有效，但没有全部达标。"]) expect(text).toContain(said);
  expect(screen.getByRole("figure").textContent).not.toContain("目标");
  expect(screen.getByText("16 项条件逐项").closest("details")!.open).toBe(true);
  const conditions = within(screen.getByText("16 项条件逐项").closest("details")!).getAllByRole("listitem").map((item) => item.textContent);
  expect(conditions).toHaveLength(16);
  expect(conditions.slice(0, 3)).toEqual(["增长多 10：没有达到（差得远）", "条件13：没有达到（差得远）", "条件14：没有达到（差得远）"]);
  expect(text).not.toContain("这里区间的下限不高于 0");
  expect(named(screen.getByRole("table", { name: "每一部分多带来了多少" }))).toEqual(["公司财报", "公开研究里的价量与风险指标", "日内成交、资金流与持有人", "自己的因子", "两种神经网络（前馈网络和 GRU）"]);
  expect(screen.getByRole("link", { name: /在回测页看完整记录/ }).getAttribute("href")).toBe("/backtests?run=backtest-1");
  expect(text).not.toContain("还没有用任何收益检验过它");
});

const GROWN_MISSED = ALL_HOLD.map((one) => (one.id === "c0" ? { ...one, passed: false } : one));
test.each([
  ["reached", { verdict: "PASS", standing: "passed" as const, conditions: ALL_HOLD }, ["目标：达到。", "达到 16 项，没有达到 0 项。", "下一步：把模型冻结（以后不再改动），再用 2013 到 2018 年的数据反向检验一次，只做这一次；通过也不算独立证实。不动用资金。"]],
  ["effective with every governance condition met", { conditions: ALL_HOLD.map((one) => (one.id === "growth_10_above" ? { ...one, passed: false } : one)) }, ["目标：没有达到。", "达到 15 项，没有达到 1 项。", "下一步：把模型冻结"]],
  ["effective with a condition missed", { conditions: GROWN_MISSED }, ["目标：没有达到。", "下一步：不冻结、不交易；登记一本只记录的纸面账"]],
  ["cannot tell", { inconclusive: true, verdict: "FAIL", standing: "failed" as const, excess: { point: 2, low: -1, high: 5 } },
    ["下一步：不冻结（不定为候选）、不交易；方向保持开放，研究按事先排好的顺序继续。", "这里区间的下限不高于 0，也没有整条落在 3 以下，所以无法判定。", "未通过，无法判定"]],
  ["closed", { verdict: "FAIL", standing: "failed" as const, excess: { point: -1, low: -4, high: 2 } }, ["每年 −1 个百分点，95% 区间 −4 到 +2。", "下一步：不冻结、不交易；同样的配置不再重跑。"]],
])("the verdict %s is said for what it is, with what comes next", async (_name, change, said) => {
  const text = await section({ ...JUDGED, ...change } as ModelResult);
  for (const one of [...ALWAYS.filter((line) => !line.startsWith("“有效”")), ...said, "需要你决定的事会出现在首页的“等你决定”里。"]) expect(text).toContain(one);
  if (!said[0].startsWith("目标：达到")) expect(text).not.toContain("目标：达到。");
});

test("a condition nobody could judge is listed as that, and leaves the goal open", async () => {
  const conditions = ALL_HOLD.map((one, at) => (at === 3 ? { ...one, passed: null, measured: null } : one));
  const text = await section({ ...JUDGED, conditions } as ModelResult);
  expect(text).toContain("目标：记录里判不出来。");
  expect(text).toContain("达到 15 项，没有达到 0 项，判不出 1 项。");
  expect(screen.getByText("无法判定（没有记录）")).toBeTruthy();
});

test("with every condition met the sixteen are folded", async () => {
  await section({ ...JUDGED, conditions: ALL_HOLD } as ModelResult);
  expect(screen.getByText("16 项条件逐项").closest("details")!.open).toBe(false);
});

test("a difference below zero is said as less, never as a negative more", async () => {
  const text = await section({ ...JUDGED, growthGap: -3.54, lessNewestRound: part("newest", -0.8, -1.2, 2.8), lessFirstRound: part("first", -1.5, -3, 0) } as ModelResult);
  for (const one of ["扣除成本后比对照低 3.54 个百分点", "比之前最新一轮的模型每年少 0.80 个百分点", "比第一轮的模型每年少 1.50 个百分点"]) expect(text).toContain(one);
  expect(text).not.toContain("多 −");
});

test("what the record lacks is said to be lacking", async () => {
  const text = await section({ ...JUDGED, growthGap: null, model: { growth: null, fall: null }, worstYear: { value: null, passed: null }, start: null, limitsKept: "not recorded", earlier: null, lessNewestRound: null } as unknown as ModelResult);
  for (const said of ["模型 没有记录，可交易股票的等权组合 11.60%。", "两者相差多少：没有记录。", "模型 没有记录，等权组合 46.80%。", "单个自然年之内最差的跌幅算不出来", "检验区间没有记录", "记录里没有这一项"]) expect(text).toContain(said);
});

test.each([
  [null, "股价调整的更正还没有算，这个结论先不要单独引用。"],
  [{ state: "unreadable" as const }, "股价调整更正的记录读不了或被改过，上面的结论不能单独引用。"],
  [{ state: "checked" as const, correction: null, worse: null }, "股价调整的更正现在不能引用：有一个组合在公式不适用的那天持有股票，要先查明原因。"],
  [{ state: "checked" as const, correction: -3, worse: "CANNOT TELL" as const }, "两个数据来源对部分股价调整不一致。按更正算，每年的超额要变 −3 个百分点，结论会变成较差的“无法判定”。上面的结论不能单独引用。"],
  [{ state: "checked" as const, correction: 0.4, worse: null }, "两个数据来源对部分股价调整不一致。按更正算，每年的超额要变 +0.40 个百分点；结论不会因此变差。"],
  [{ state: "checked" as const, correction: -0.0001, worse: null }, "两个数据来源对部分股价调整不一致。按更正算，每年的超额变化不到 0.01 个百分点；结论不会因此变差。"],
  [{ state: "checked" as const, correction: -0.004, worse: "CANNOT TELL" as const }, "两个数据来源对部分股价调整不一致。按更正算，每年的超额变化不到 0.01 个百分点，但结论会变成较差的“无法判定”。上面的结论不能单独引用。"],
])("the correction for the price steps stands beside the verdict: %j", async (priceSteps, said) => {
  open({ status: "effective", result: { ...JUDGED, priceSteps } as ModelResult });
  expect(await screen.findByText(said)).toBeTruthy();
});

test.each(["preparing", "running"])("a published result while the register still says %s is not given the register's old sentence", async (status) => {
  open({ status, result: JUDGED, answer: "还没有算过任何收益。" });
  expect(await screen.findByText("研究登记还没有更新：下面是已经发布的结果，登记里的状态和说法还是旧的。")).toBeTruthy();
  const section = screen.getByRole("region", { name: "检验结果" }).textContent!;
  expect(section).not.toContain("还没有算过任何收益");
  const line = (await screen.findByText("进度：")).closest("p")!.textContent!;
  expect(line).toContain("结果已经发布，研究登记还没有更新");
  expect(line).not.toContain("还没有用任何收益检验过");
});

const STYLE_IDS = ["small size", "low volatility", "low turnover", "reversal", "value"];
const WHERE = { state: "published" as const, sourcePath: "runtime/research/ALPHA_C37/where_from.json", left: part("left", 2, -1, 5), explained: 0.25, main: "small size" as string | null,
  styles: STYLE_IDS.map((id, at) => ({ id, explains: [4, 0.5, -0.25, 0.75, 0][at], slopeLow: 0.1, slopeHigh: 0.3 })),
  size: ["small", "middle", "large", "weights", "rest"].map((id, at) => part(id, at + 1, at, at + 2)), shares: { small: 0.5, middle: 0.3, large: 0.2 } };

test.each([
  ["small size", "多出来的收益，大部分来自这一种风格：小市值。"],
  ["small size against", "多出来的收益，大部分来自与“小市值”相反的一侧。"],
  ["rest", "多出来的收益，大部分是五种常见风格解释不了的。"],
  [null, "按记录，看不出哪一部分是主要来源。"],
])("where the gain came from is shown with the sentence the record supports: %s", async (main, said) => {
  const against = main?.endsWith(" against") ?? false;
  const text = await section({ ...JUDGED, whereFrom: { ...WHERE, main: against ? "small size" : main, against } } as ModelResult);
  for (const one of [said, "这一节只是描述，不决定任何结论", "五种风格各自的数字没有区间", "说的是起伏，不是收益", "−1 到 +5", "小市值 50%，中市值 30%，大市值 20%"]) expect(text).toContain(one);
  const styles = within(screen.getByRole("table", { name: "多出来的收益按风格拆开" })).getAllByRole("row").slice(1).map((row) => row.textContent);
  expect(styles).toEqual(["小市值+4", "低波动+0.50", "低换手−0.25", "反转（买近 20 日涨得少的）+0.75", "低估值（账面市值比高）0", "五种风格解释不了的部分+2", "合计+7"]);
  expect(named(screen.getByRole("table", { name: "按市值大小分开看" }))).toEqual(["在小市值的三分之一里挑股票", "在中市值的三分之一里挑股票", "在大市值的三分之一里挑股票", "三档各放多少钱", "成本和其他"]);
});

test("a file of the sources that cannot be read is said to be that", async () => {
  const text = await section({ ...JUDGED, whereFrom: { state: "unreadable", sourcePath: "runtime/research/ALPHA_C37/where_from.json" } } as ModelResult);
  expect(text).toContain("收益来源的文件读不了或被改过，不显示数字");
  expect(text).not.toContain("还没有算出来");
});

test("a published run that cannot be read gives no figure", async () => {
  open({ status: "effective", result: { state: "unreadable", sourcePath: "runtime/research/ALPHA_C37" } });
  expect(await screen.findByText("发布的结果读不了或被改过，不显示任何数字。")).toBeTruthy();
  expect(screen.queryByText(/百分点/, { selector: ".atlas-surface-body strong" })).toBeNull();
});

test("a study that was closed without a run says why, from the register", async () => {
  open({ status: "blocked", answer: "数据门没有通过，本轮不运行。" });
  expect(await screen.findByText("检验没有跑完或没有跑成，没有结论，也没有任何数字。")).toBeTruthy();
  expect(screen.getByText("数据门没有通过，本轮不运行。")).toBeTruthy();
});

test("after the verdict nothing is said to be not counted yet: what the run used, or that it cannot be read", async () => {
  const inputs = { ...INPUTS, count: { designed: 10, in: 6, coverage: 0, unchecked: 4, waiting: 0, verifying: 0, out: 0, unknown: 0 } };
  open({ status: "effective", result: JUDGED, inputs });
  expect(await screen.findByText("本轮用了多少列：定参结果读不全，这里说不了。")).toBeTruthy();
  const text = document.body.textContent!;
  expect(text).toContain("4 列（日内成交和资金两组）本轮用没用，定参结果读不到");
  expect(text).not.toContain("现在不算进");
  expect(text).not.toContain("覆盖还没核对");
});

test.each([
  ["preparing", undefined, "正在准备，还没有用任何收益检验过。"],
  ["registered", undefined, "已经登记，等着运行唯一一次检验。"],
  ["running", undefined, "检验正在运行。"],
  ["blocked", undefined, "检验没有跑完或没有跑成，没有结论。"],
  ["effective", { point: 7, low: 2, high: 12 }, "检验结果：有效，但没有全部达标。扣除成本后每年比等权组合多 7 个百分点（95% 区间 +2 到 +12）。结果还没有发布到工作台。"],
])("the first screen of the start page says from the register that the hybrid is %s", async (status, excess, said) => {
  open({ path: "/", status, excess });
  expect(await screen.findByText(said)).toBeTruthy();
  expect(screen.getByRole("link", { name: "看输入与结果" }).getAttribute("href")).toBe("/factors?view=model");
});

test("while files are being checked no count is given that may be too low", async () => {
  const [size] = INPUTS.items;
  const inputs = { ...INPUTS, items: [{ ...size, now: "verifying" as const }], count: { designed: 300, in: 58, coverage: 0, unchecked: 0, waiting: 0, verifying: 283, out: 0, unknown: 0 },
    groups: { ...INPUTS.groups, B: { columns: 64, taking: 0, verifying: 64, tables: [{ ...INPUTS.groups.B!.tables[0], state: "verifying" as const }] } }, progress: { ...INPUTS.progress, verifying: 1 } };
  open({ inputs });
  expect(await screen.findByText("有多少列参加：核对中。有数据文件还在核对指纹，核对完再给数。")).toBeTruthy();
  const text = document.body.textContent!;
  expect(text).toContain("张：文件指纹核对中");
  expect(text).toContain("进不进模型的项数和列数：核对中。");
  expect(within(screen.getByRole("table", { name: "六组信息" })).getByRole("row", { name: /公开研究里/ }).textContent).toContain("核对中");
  for (const wrong of ["58 列", "现在 0", "本轮用了 0", "至少", "283 列"]) expect(text).not.toContain(wrong);
  expect(screen.getByRole("navigation", { name: "按进不进模型筛选" }).textContent).toContain("进模型不在内");
});

const shown = { ...JUDGED, excess: { point: 3.12, low: -2.35, high: 8.61 }, priceSteps: null } as Extract<ModelResult, { state: "published" }>;
test.each([
  ["missed", shown, ["目标没有达到：16 项条件里有 3 项没有达到。", "扣除成本后每年比等权组合多 3.12 个百分点（95% 区间 −2.35 到 +8.61），2019-01 至 2025-08。", "最大跌幅 41.20%。"]],
  ["reached", { ...shown, conditions: ALL_HOLD }, ["目标达到。"]],
  ["less", { ...shown, excess: { point: -1.5, low: -4, high: 1 } }, ["扣除成本后每年比等权组合少 1.50 个百分点（95% 区间 −4 到 +1），2019-01 至 2025-08。"]],
  ["worse with the correction", { ...shown, priceSteps: { state: "checked", correction: -3, worse: "CANNOT TELL" } }, ["按股价调整更正算，结论会变差，不能单独引用。"]],
])("the line of the start page for a published result (%s) says the goal first, and never that it is still running", async (_name, result, said) => {
  open({ path: "/", status: "running", result: result as ModelResult });
  const line = (await screen.findByText(said[0], { exact: true })).closest("p")!.textContent!;
  for (const one of said) expect(line).toContain(one);
  expect(line).not.toContain("正在运行");
});

test("while the test runs the line and the model page say when its verdict is due", async () => {
  open({ status: "running", expected: "2027-01-02" });
  expect(await screen.findByText("预计 2027-01-02 出结论。", { exact: false })).toBeTruthy();
  cleanup();
  open({ path: "/", status: "running", expected: "2027-01-02" });
  expect(await screen.findByText("检验正在运行，预计 2027-01-02 出结论。")).toBeTruthy();
});

const NOT_COMPUTED = "股价调整的更正还没有算，这个结论先不要单独引用。";
test.each([
  ["not computed yet", null, NOT_COMPUTED],
  ["not to be quoted", { state: "checked" as const, correction: null, worse: null }, "股价调整的更正现在不能引用，这个结论不能单独引用。"],
  ["unreadable", { state: "unreadable" as const }, "股价调整更正的记录读不了，这个结论不能单独引用。"],
])("the line of the start page warns when the correction is %s", async (_name, priceSteps, said) => {
  open({ path: "/", status: "effective", result: { ...shown, priceSteps } });
  expect((await screen.findByText(said)).closest(".ops-hybrid")).toBeTruthy();
});

test("the model page says once that the correction is not computed yet", async () => {
  await section({ ...JUDGED, priceSteps: null } as ModelResult);
  expect(screen.getAllByText(NOT_COMPUTED)).toHaveLength(1);
});

test("the line of the start page does not say a test is running while the result is still being read", async () => {
  open({ path: "/", status: "running", result: "never" });
  await new Promise((done) => setTimeout(done, 200));          // the register has answered by now, the result has not
  expect(screen.queryByText(/正在运行/)).toBeNull();
});

test.each([
  ["an unreadable result", { state: "unreadable" as const, sourcePath: "runtime/research/ALPHA_C37" }, "结果已经发布，但读不了或被改过，不显示数字。"],
  ["an answer that failed", "fails" as const, "读不到检验结果。"],
])("the line of the start page says %s, not that it is waiting", async (_name, result, said) => {
  open({ path: "/", status: "running", result });
  expect((await screen.findByText(said)).closest("p")!.textContent).not.toContain("正在运行");
});

test("a goal nobody could judge is not said to be missed on the start page", async () => {
  open({ path: "/", status: "effective", result: { ...shown, conditions: ALL_HOLD.map((one, at) => (at === 2 ? { ...one, passed: null } : one)) } as ModelResult });
  const line = (await screen.findByText("目标达没达到，记录里判不出来。")).closest("p")!.textContent!;
  expect(line).not.toContain("目标没有达到");
});
