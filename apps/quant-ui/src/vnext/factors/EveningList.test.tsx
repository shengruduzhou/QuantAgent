import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { EveningList, ModelResult } from "../../api/types";
import { FactorCenterPage } from "../../pages/FactorCenterPage";
import { CONTRIBUTIONS, evening, keptStock, NOTHING, pair, RESULT, ROUNDED, stock } from "../../test/evening";
import { REGISTER } from "../../test/register";
import { HybridLine } from "../dashboard/HybridLine";
import { topShare } from "./EveningList";
import { eveningLine } from "./eveningState";
import { FOR_ALL, MODEL_AGE, ON_PARTS, ROUNDING, topSentence } from "./ruleFour";

const say = (verdict: string, inconclusive = false): string => topSentence({ verdict, inconclusive } as Extract<ModelResult, { state: "published" }>) ?? "";
const [REACHED, EFFECTIVE, CANNOT, CLOSED] = [say("PASS"), say("EFFECTIVE"), say("FAIL", true), say("FAIL")];

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const Address = (): JSX.Element => <output aria-label="地址">{useLocation().search}</output>;

function open({ data = evening(), result = RESULT, path = "/factors?view=list", fails = "", parts = CONTRIBUTIONS, later: estimate }: { data?: EveningList; result?: ModelResult | null; path?: string; fails?: string; parts?: typeof CONTRIBUTIONS; later?: { low: number; high: number } } = {}): ReturnType<typeof vi.fn> {
  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (fails && url.includes(fails)) return new Response("{}", { status: 503 });
    const answer = url.includes("/contributions") ? parts : url.includes("/factors/evening-list") ? data : url.includes("/factors/model-result") ? result : url.includes("/register") ? { ...REGISTER, questions: [...(REGISTER.questions ?? []), { id: "ALPHA_C37", limits: ["限制甲", "限制乙"], later: estimate }] } : null;
    return new Response(JSON.stringify({ status: "ready", data: answer, issues: [] }), { headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetch);
  vi.stubGlobal("EventSource", class { addEventListener(): void {} close(): void {} });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}>{path === "/" ? <HybridLine /> : <FactorCenterPage />}<Address /></MemoryRouter>
    </QueryClientProvider>,
  );
  return fetch;
}

const text = (): string => document.body.textContent ?? "";
const table = (): Promise<HTMLElement> => screen.findByRole("table", { name: "名单上的股票" });
const names = async (): Promise<string[]> => within(await table()).getAllByRole("link").map((link) => link.textContent ?? "");
/** The list's own page names the next list in fewer words than the start page does. */
const here = (words: string): string => words.replace(/^下一份名单按计划在(?: (\S+) 晚上生成。)?/, (_all, day) => (day ? `下一份按计划在 ${day} 晚上。` : "下一份按计划在"));

test("the share from the top", () => {
  expect([0.5, 0.495, 0.49, 0.489, 0, -0.5].map(topShare)).toEqual([1, 1, 1, 2, 50, 100]);
});

test("a list: the verdict and what it did not pass, then the day, the counts, the marks and the next one", async () => {
  open();
  await table();
  expect(await screen.findByText(EFFECTIVE)).toBeTruthy();
  // one missed condition stands in the line of the goal, and no list repeats it
  expect(text()).toContain("目标没有达到：2 项条件里有 1 项没有达到：最差一年（34%）。");
  expect(text()).not.toContain("区间下端高于 0（");
  expect(text()).not.toContain("最差一年：没有达到");
  expect(text()).toContain("扣除成本后每年比等权组合多 7.50 个百分点（95% 区间 +1.25 到 +13.50）");
  expect(screen.getByRole("heading", { name: "2027-01-12 晚上的名单" })).toBeTruthy();
  expect(text()).toContain("4 只，其中 2 只是新进的。");
  expect(text()).toContain("新进：2027-01-05 的名单上没有。");
  expect(text()).toContain("这是研究记录，不投入资金。模型每五个交易日选一次股票：得分高的优先，但各行业和大中小市值的比例贴近全市场，上一份名单里的股票有加分，所以选出的不是单纯得分最高的那些。下一份按计划在 2027-01-19 晚上。");
  for (const said of ["分钟线不全。", "一项公告缺。", "供应商晚录的增减持未计入。", "当晚打分 3000 只股票。"]) expect(text()).toContain(said);
  // the fixed words once each, though the program writes some of them into its notes; its older sentence for all is not shown
  for (const fixed of [EFFECTIVE, FOR_ALL, MODEL_AGE]) expect(text().split(fixed).length).toBe(2);
  expect(text()).not.toContain("不是交易建议");
  // said once, at the top: not again among the words on the table
  expect(text().split("单纯得分最高").length).toBe(2);
  // The verdict stands above the list.
  expect(text().indexOf(EFFECTIVE)).toBeLessThan(text().indexOf("晚上的名单"));
});

test("a verdict that is not “effective” has no sentence for it, and the warning against advice stays", async () => {
  open({ result: { ...(RESULT as object), verdict: "CANNOT TELL", standing: "failed", inconclusive: true } as ModelResult });
  await table();
  expect(await screen.findByText("未通过，无法判定")).toBeTruthy();
  expect(text()).not.toContain(EFFECTIVE);
  expect(text()).toContain("这不是买卖建议");
});

test("a published result that cannot be read gives no figure", async () => {
  open({ result: { state: "unreadable", sourcePath: "runtime/x" } });
  expect(await screen.findByText("发布的结果读不了或被改过，不显示任何数字。")).toBeTruthy();
  expect(text()).not.toContain("95%");
});

test("the table: top shares, new ones, a link to the stock, sorting, industry and search; no price and no way to order", async () => {
  open();
  const rows = within(await table()).getAllByRole("row");
  expect(rows[1].textContent).toContain("样本0");
  for (const cell of ["电子", "前 1%", "前 20%", "前 70%", "前 50%", "新进"]) expect(rows[1].textContent).toContain(cell);
  expect(within(rows[1]).getByRole("link").getAttribute("href")).toBe("/stock-replay?symbol=600000.SH");
  fireEvent.change(screen.getByRole("combobox", { name: "排序" }), { target: { value: "gru" } });
  expect(await names()).toEqual(["样本3", "样本2", "样本1", "样本0"]);
  fireEvent.change(screen.getByRole("combobox", { name: "行业" }), { target: { value: "银行" } });
  expect(await names()).toEqual(["样本3", "样本1"]);
  fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: "600001" } });
  expect(await names()).toEqual(["样本1"]);
  expect(text()).toContain("符合的有 1 只（名单共 4 只）。");
  fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: "没有这只" } });
  expect(screen.getByText("没有符合的股票。")).toBeTruthy();
  expect(screen.queryByRole("button", { name: /下单|导出|买入|卖出/ })).toBeNull();
  for (const word of ["价格", "收益率", "胜率"]) expect(text()).not.toContain(word);
});

test("the contributions open under their row from the keyboard's button, group by learner, never summed", async () => {
  const fetch = open();
  await table();
  const button = screen.getByRole("button", { name: "分数构成：样本1" });
  expect(button.getAttribute("aria-expanded")).toBe("false");
  button.focus();
  expect(document.activeElement).toBe(button);
  fireEvent.click(button);
  const parts = await screen.findByRole("table", { name: "各组输入对每种方法的贡献" });
  expect(button.getAttribute("aria-expanded")).toBe("true");
  expect(fetch.mock.calls.map(([url]) => String(url)).some((url) => url.includes("day=2027-01-12&symbol=600001.SH"))).toBe(true);
  expect(within(parts).getAllByRole("columnheader").map((cell) => cell.textContent)).toEqual(["输入的组", "岭回归", "LightGBM", "前馈网络", "GRU"]);
  expect(within(parts).getAllByRole("row").slice(1).map((row) => within(row).getAllByRole("cell").map((cell) => cell.textContent))).toEqual([
    ["+0.0123", "-0.0040", "—", "—"], ["—", "—", "+0.5000", "—"], ["—", "—", "—", "-0.2500"], ["—", "+0.0020", "—", "—"],
  ].map((row) => row.map((cell) => cell.replace("-", "−"))));
  expect(text()).not.toContain("合计");
  expect(button.getAttribute("aria-label")).toContain(button.textContent);
  expect(document.getElementById(button.getAttribute("aria-controls") ?? "")?.contains(parts)).toBe(true);
  expect(button.getAttribute("aria-label")).toBe("收起分数构成：样本1");
  // The opened block takes the whole width of the list.
  expect(parts.closest("td")?.getAttribute("colspan")).toBe(String(within(await table()).getAllByRole("columnheader", { hidden: false }).length - within(parts).getAllByRole("columnheader").length));
  fireEvent.click(button);
  expect(screen.queryByRole("table", { name: "各组输入对每种方法的贡献" })).toBeNull();
});

test("contributions that cannot be read say so", async () => {
  open({ fails: "/contributions" });
  await table();
  fireEvent.click(screen.getByRole("button", { name: "分数构成：样本0" }));
  expect(await screen.findByText("读不到这只股票的贡献")).toBeTruthy();
});

test("another day is chosen in the address", async () => {
  const fetch = open();
  await table();
  fireEvent.change(screen.getByRole("combobox", { name: "看哪一天的名单" }), { target: { value: "2027-01-05" } });
  expect(screen.getByLabelText("地址").textContent).toBe("?view=list&day=2027-01-05");
  await table();
  expect(fetch.mock.calls.some(([url]) => String(url).includes("evening-list?day=2027-01-05"))).toBe(true);
});

const WHY = pair("来源还没有公布当天的行情。", "The source has not published the day yet.");
/** One evening after the newest list, as the server tells it. */
const later = (what: EveningList["since"][number]["what"], day = "2027-01-19", why = [WHY], hadList = false): EveningList["since"][number] => ({ day, what, why: what === "kept" || what === "unrecorded" ? [] : why, hadList });
const states: Array<[string, Partial<EveningList>, Partial<EveningList["status"]>, string[]]> = [
  ["nothing yet", NOTHING, { state: "missing", day: null }, ["还没有名单。第一份按计划最早在 2027-01-19 晚上生成。"]],
  ["being collected", {}, { state: "collecting", day: "2027-01-19" }, ["2027-01-19 晚上的名单正在做：在取数据、算模型要的指标。"]],
  ["data collected on another day", {}, { state: "collecting", day: "2027-01-15", listDay: false }, ["2027-01-15 的数据正在收集；下一份名单按计划在 2027-01-19 晚上生成。"]],
  ["refused for now", {}, { state: "refused", day: "2027-01-19", why: [WHY], nextTry: "2027-01-19T22:40:00+08:00" }, ["2027-01-19 晚上暂时不能打分，2027-01-19 22:40（北京时间）再试一次。", WHY.zh]],
  ["data refused on another day", {}, { state: "refused", day: "2027-01-15", listDay: false, why: [WHY] }, ["2027-01-15 的数据暂时还不能用。", WHY.zh, "下一份名单按计划在 2027-01-19 晚上生成。"]],
  ["no list that evening", { since: [later("none")] }, { state: "noList", day: "2027-01-19", why: [WHY] }, ["2027-01-19 晚上没有生成名单。", `原因：${WHY.zh}`, "下一份名单按计划在"]],
  ["another day's data not had", {}, { state: "noList", day: "2027-01-15", listDay: false }, ["2027-01-15 的数据没有取全；这一天本来不出名单。这天的数据如果再也取不到，2027-01-19 的名单可能出不来。"]],
  ["none within the limits", { newest: { day: "2027-01-19", verdict: "kept", holds: true }, since: [later("kept")] }, { state: "kept", day: "2027-01-19" }, ["2027-01-19 晚上没有生成名单。", "原因：在限制内排不出名单。", "下一份名单按计划在"]],
  ["none within the limits, no status", { newest: { day: "2027-01-19", verdict: "kept", holds: true }, since: [later("kept")] }, { state: "torn" }, ["2027-01-19 晚上没有生成名单。", "运行状态的记录读不了"]],
  ["a kept evening whose files do not hold", { newest: { day: "2027-01-19", verdict: "kept", holds: false } }, { state: "kept", day: "2027-01-19" }, ["2027-01-19 晚上的文件和记录对不上。"]],
  ["stopped", {}, { state: "stopped", day: "2027-01-19", step: pair("取分钟线", "minute bars"), why: [WHY] }, ["2027-01-19 晚上程序出错停了，停在：取分钟线。", WHY.zh]],
  ["stopped on another day", {}, { state: "stopped", day: "2027-01-15", listDay: false, step: pair("取分钟线", "minute bars") }, ["收集 2027-01-15 的数据时程序出错停了，停在：取分钟线。", "这天的数据如果补不上，2027-01-19 的名单可能出不来。"]],
  ["a torn status", {}, { state: "torn" }, ["运行状态的记录读不了，现在在做什么不知道。", "下一份名单按计划在 2027-01-19 晚上生成。"]],
  ["an old status", {}, { state: "stale" }, ["运行状态的记录是旧的（写于 2027-01-12 23:00（北京时间）），之后做了什么不知道。"]],
  ["no status beside a list", {}, { state: "missing" }, ["没有运行状态的记录。"]],
  ["the calendar's end", { calendar: "ends", nextListDay: null }, {}, ["交易日历到这里就结束了，之后没有名单日。"]],
  ["no calendar", { calendar: "unreadable", nextListDay: null }, {}, ["交易日历读不了，下一份名单是哪天不知道。"]],
  ["files that do not match", { state: "unreadable", broken: "hash", list: null }, {}, ["这一晚的文件和记录的指纹对不上，一行也不显示。", "runtime/paper/hybrid_evening"]],
  ["files that are not right", { state: "unreadable", broken: "files", list: null }, {}, ["这一晚的文件不是应有的样子，一行也不显示。"]],
  ["broken records", { state: "unreadable", broken: "ledger", list: null, days: [], newest: null, nextListDay: null }, { state: "missing" }, ["名单的记录互相对不上，在有人查看之前不显示任何名单。"]],
  ["no published result", { ...NOTHING, state: "noResult", nextListDay: null }, { state: "missing" }, ["登记检验的结果现在没有发布、读不了或已作废，所以不显示任何名单。"]],
];

test.each(states)("%s has its own words", async (_name, data, status, words) => {
  open({ data: evening(data, status) });
  expect(await screen.findByText(here(words[0]), { exact: false })).toBeTruthy();
  for (const word of words) expect(text()).toContain(here(word));
  expect(screen.queryByRole("table", { name: "名单上的股票" }) === null).toBe(data.list === null);
  if (data.broken === "ledger" || data.state === "noResult") expect(text()).not.toMatch(/还没有名单|下一份(名单)?按计划在/);
});

test.each(states)("the start page says it too: %s", async (_name, data, status, words) => {
  open({ data: evening(data, status), path: "/" });
  expect(await screen.findByRole("link", { name: "看晚间名单" })).toBeTruthy();
  for (const word of words.filter((one) => !one.startsWith("runtime/"))) expect(text()).toContain(word === WHY.zh ? "" : word);
  const missed = Boolean(data.since?.length);
  expect(text().includes("最近一份名单：2027-01-12，4 只。")).toBe(data.list !== null && !missed);
});

test("the first list has nothing to compare with", async () => {
  const data = evening({ days: ["2027-01-12"] });
  open({ data: { ...data, list: data.list && { ...data.list, before: null, marks: [] } } });
  await table();
  expect(text()).toContain("4 只，这是第一份名单。");
  expect(text()).not.toContain("看这份名单要记住");
  expect(screen.queryByRole("checkbox")).toBeNull();
  expect(screen.queryByRole("combobox", { name: "看哪一天的名单" })).toBeNull();
});

test("when the server cannot be asked the page says so", async () => {
  open({ fails: "/factors/evening-list" });
  expect(await screen.findByText("读不到晚间名单")).toBeTruthy();
});

const line = (data: Partial<EveningList>, status: Partial<EveningList["status"]> = {}): string => eveningLine(evening(data, status)).line;
const none: Partial<EveningList> = { ...NOTHING, newest: null };

test("beside broken records or without a result, nothing says that there is no list yet or when one comes", () => {
  expect(line({ state: "unreadable", broken: "ledger", list: null, days: [], newest: null })).toBe("");
  expect(line({ ...none, state: "noResult" })).not.toContain("名单还没有");
});

test("without an earlier list no sentence speaks of one that stays, and “none yet” is said once", () => {
  const ended = line({ ...none, since: [later("none")] }, { state: "noList", day: "2027-01-19" });
  const kept = line({ ...none, since: [later("kept")] }, { state: "kept", day: "2027-01-19" });
  for (const said of [ended, kept]) {
    expect(said).not.toContain("沿用");
    expect(said.split("还没有名单").length).toBe(2);
    expect(said).toContain("第一份名单按计划最早在 2027-01-19 晚上生成。");
  }
});

test("on a session that is no list day the page never says that a list is being made", () => {
  for (const state of ["collecting", "refused", "noList", "stopped"] as const) expect(line({}, { state, day: "2027-01-15", listDay: false })).not.toContain("晚上的名单正在做");
});

test.each([["PASS", false, REACHED], ["EFFECTIVE", false, EFFECTIVE], ["FAIL", true, CANNOT], ["FAIL", false, CLOSED]] as const)(
  "the sentence of rule 4 for %s (inconclusive: %s)", async (verdict, inconclusive, sentence) => {
    open({ result: { ...(RESULT as object), verdict, inconclusive, standing: verdict === "PASS" ? "passed" : verdict === "FAIL" ? "failed" : "effective" } as ModelResult });
    expect(await screen.findByText(sentence)).toBeTruthy();
    expect(screen.getByRole("heading", { name: "登记检验的结论（检验区间 2019-01-02 至 2025-08-29）" })).toBeTruthy();
  });

test("a verdict not to be quoted alone says so", async () => {
  open({ result: { ...(RESULT as object), priceSteps: null } as ModelResult });
  expect(await screen.findByText("股价调整的更正还没有算，这个结论先不要单独引用。")).toBeTruthy();
});

test("without a published result there is no verdict block, no row and one sentence", async () => {
  open({ data: evening({ ...NOTHING, state: "noResult" }) });
  expect(await screen.findByText("登记检验的结果现在没有发布、读不了或已作废，所以不显示任何名单。", { exact: false })).toBeTruthy();
  expect(screen.queryByRole("heading", { name: /登记检验的结论/ })).toBeNull();
});

/** Rule 4: nothing wider than this. A column, a button or a link more is a change of what is shown, and has to be made here too. */
test("the page holds exactly these columns, controls and links", async () => {
  open();
  await table();
  await screen.findByText(EFFECTIVE);
  expect(within(await table()).getAllByRole("columnheader").map((cell) => cell.textContent)).toEqual(["名次", "股票名称", "分数构成", "分数", "行业", "市值档", "岭回归", "LightGBM", "前馈网络", "GRU", "新进"]);
  // the place stands first and the name still names the row
  expect(within((await table()).querySelector("tbody tr") as HTMLElement).getByRole("rowheader").textContent).toBe("样本0600000.SH");
  expect(screen.getAllByRole("button").map((one) => one.getAttribute("aria-label") ?? one.textContent)).toEqual([
    "单因子读数", "混合模型", "晚间名单", "分数构成：样本0", "分数构成：样本1", "分数构成：样本2", "分数构成：样本3",
  ]);
  expect(screen.getAllByRole("link").map((one) => one.getAttribute("href"))).toEqual([
    "/factors?view=model", ...[0, 1, 2, 3].map((at) => `/stock-replay?symbol=60000${at}.SH`),
  ]);
  expect(screen.getAllByRole("combobox").map((one) => one.closest(".atlas-field")?.querySelector("label")?.textContent)).toEqual(["看哪一天的名单", "行业", "排序"]);
  expect(screen.getAllByRole("checkbox").map((one) => one.closest("label")?.textContent)).toEqual(["只看新进"]);
  expect(screen.getAllByRole("searchbox")).toHaveLength(1);
  expect(within((await table()).querySelector("tbody tr") as HTMLElement).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["1", "分数构成", "0.400", "电子", "小", "前 1%", "前 20%", "前 70%", "前 50%", "新进"]);
});

test("sorting by size and searching by name", async () => {
  open();
  await table();
  fireEvent.change(screen.getByRole("combobox", { name: "排序" }), { target: { value: "size" } });
  expect(await names()).toEqual(["样本0", "样本3", "样本1", "样本2"]);
  fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: "样本2" } });
  expect(await names()).toEqual(["样本2"]);
});

test("on a narrow pane the rows are cards and the contributions open inside them", async () => {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(360);
  open();
  const button = await screen.findByRole("button", { name: "分数构成：样本1" });
  const cards = screen.getByRole("list", { name: "名单上的股票" });
  fireEvent.click(screen.getByRole("button", { name: "分数构成：样本1" }));
  const title = await screen.findByRole("heading", { name: "样本1（600001.SH）的分数构成" });
  expect(cards.contains(title)).toBe(true);
  expect(button).toBeTruthy();
  vi.restoreAllMocks();
});

test("a broken older day: the chooser shows that day, and the newest can be chosen", async () => {
  open({ data: evening({ state: "unreadable", broken: "files", list: null }), path: "/factors?view=list&day=2027-01-05" });
  const chooser = await screen.findByRole("combobox", { name: "看哪一天的名单" });
  expect((chooser as HTMLSelectElement).value).toBe("2027-01-05");
  fireEvent.change(chooser, { target: { value: "2027-01-12" } });
  expect(screen.getByLabelText("地址").textContent).toBe("?view=list");
});

const old = (): EveningList => evening({ list: { ...evening().list!, day: "2027-01-05", before: null } }, { state: "collecting", day: "2027-01-19" });

test("an older list says so at the top, leads to the newest one, and speaks of neither tonight nor the next list", async () => {
  open({ data: old(), path: "/factors?view=list&day=2027-01-05" });
  await table();
  expect(text()).toContain("这是 2027-01-05 的旧名单，最新一份是 2027-01-12。");
  expect(text()).not.toMatch(/下一份(名单)?按计划在|正在做/);
  cleanup();
  open({ data: { ...old(), status: evening().status }, path: "/factors?view=list&day=2027-01-05" });
  await table();
  expect(text()).not.toMatch(/下一份(名单)?按计划在/);
  fireEvent.click(screen.getByRole("button", { name: "看最新一份" }));
  expect(screen.getByLabelText("地址").textContent).toBe("?view=list");
});

test.each([
  ["none within the limits", { since: [later("kept")] }, { state: "kept" as const, day: "2027-01-19" }, "在限制内排不出名单。"],
  ["ended without one", { since: [later("none")] }, { state: "noList" as const, day: "2027-01-19", why: [WHY] }, WHY.zh],
])("an evening without a list (%s): said first, with the reason and the next day", async (_name, data, status, reason) => {
  open({ data: evening(data, status) });
  await table();
  expect(text()).toContain("2027-01-19 晚上没有生成名单。");
  expect(text()).toContain("下面是 2027-01-12 的旧名单。");
  expect(text()).toContain(`原因：${reason}`);
  expect(text()).toContain("下一份按计划在");
  expect(text()).not.toContain("沿用");
});

test("the start page says the same, with the first reason", async () => {
  open({ data: evening({ since: [later("none", "2027-01-19", [WHY, pair("第二个原因。", "Second.")])] }, { state: "noList", day: "2027-01-19" }), path: "/" });
  expect(await screen.findByText("2027-01-19 晚上没有生成名单。", { exact: false })).toBeTruthy();
  expect(text()).toContain("最近一份名单是 2027-01-12 的旧名单。");
  expect(text()).toContain(`原因：${WHY.zh}`);
  expect(text()).not.toContain("第二个原因。");
  expect(text()).not.toContain("最近一份名单：");
  expect(text()).toContain("只看，不下单");
});

const AGAIN = pair("第二遍的分数不同。", "The second scores differ.");
const VOIDED: Partial<EveningList> = {
  days: ["2027-01-05"], void: ["2027-01-12"], since: [later("void", "2027-01-12", [AGAIN], true)],
  newest: { day: "2027-01-12", verdict: "void", holds: true }, list: { ...evening().list!, day: "2027-01-05", before: null },
};
const chooser = (): HTMLSelectElement => screen.getByRole("combobox", { name: "看哪一天的名单" }) as HTMLSelectElement;
const notice = (): string => screen.getByRole("status", { name: "先看这里" }).textContent ?? "";

test("a void evening shows no stock of its own: the chooser names the list that is shown, and the void day cannot be chosen", async () => {
  open({ data: evening(VOIDED) });
  await table();
  expect(notice()).toBe("2027-01-12 的名单已作废。第二遍的分数不同。下一份名单仍把 2027-01-05 的那份当作上一份。第一次的结果只留作查原因，不要使用。下面是 2027-01-05 的旧名单。");
  expect([...chooser().options].map((one) => [one.textContent, one.disabled])).toEqual([["2027-01-12（已作废）", true], ["2027-01-05", false]]);
  expect(chooser().value).toBe("2027-01-05");
  expect(screen.getByText("2027-01-05 的旧名单")).toBeTruthy();
});

test("the notice stays when the older day is chosen by hand, whatever became of the newest evening", async () => {
  open({ data: evening(VOIDED), path: "/factors?view=list&day=2027-01-05" });
  await table();
  expect(notice()).toContain("2027-01-12 的名单已作废。第二遍的分数不同。下一份名单仍把 2027-01-05 的那份当作上一份。第一次的结果只留作查原因，不要使用。下面是 2027-01-05 的旧名单。");
  expect(screen.getByText("2027-01-05 的旧名单")).toBeTruthy();
});

test("an older list beside a newer one and a later evening without a list: one notice says all three", async () => {
  open({ data: evening({ since: [later("none")], list: { ...evening().list!, day: "2027-01-05" } }), path: "/factors?view=list&day=2027-01-05" });
  await table();
  expect(notice()).toContain(`2027-01-19 晚上没有生成名单。原因：${WHY.zh}下面是 2027-01-05 的旧名单；最近一份名单是 2027-01-12 的。`);
  expect(screen.getAllByRole("status", { name: "先看这里" })).toHaveLength(1);
});

test("the newest list, with nothing after it, has neither notice nor strip", async () => {
  open();
  await table();
  expect(screen.queryByRole("status", { name: "先看这里" })).toBeNull();
  expect(text()).not.toContain("的旧名单");
});

test("after a void evening, a later one without a list is said first, then the void one", () => {
  const said = line({ ...VOIDED, since: [later("none"), later("void", "2027-01-12", [AGAIN], true)] }, { state: "noList", day: "2027-01-19" });
  expect(said.indexOf(`2027-01-19 晚上没有生成名单。原因：${WHY.zh}`)).toBeGreaterThanOrEqual(0);
  expect(said.indexOf("2027-01-12 的名单已作废。")).toBeGreaterThan(said.indexOf("2027-01-19"));
  expect(said.split(WHY.zh).length).toBe(2);
});

test("an older void evening asked for by its address is said to be void, beside the list before it", async () => {
  open({ data: evening({ days: ["2027-01-19", "2027-01-05"], void: ["2027-01-12"], voided: { day: "2027-01-12", why: AGAIN, hadList: true }, list: { ...evening().list!, day: "2027-01-05" } }), path: "/factors?view=list&day=2027-01-12" });
  await table();
  expect(notice()).toContain("2027-01-12 的名单已作废。第二遍的分数不同。下面是 2027-01-05 的旧名单；最近一份名单是 2027-01-19 的。");
  expect(chooser().value).toBe("2027-01-05");
  // asked for by its address, not an old list chosen by hand: the next list is still named
  expect(text()).toContain("下一份按计划在 2027-01-19 晚上。");
  // an evening that has a newer list after it says nothing of the next one's
  expect(notice()).not.toContain("当作上一份");
});

test("of a void evening the command's state is not said beside the notice", () => {
  const said = line(VOIDED, { state: "stopped", day: "2027-01-12", why: [WHY] });
  expect(said).not.toContain("程序出错停了");
  expect(said).not.toContain(WHY.zh);
});

test("while a list is current, choosing the newest in the chooser leads to the address without a day", async () => {
  open({ data: evening(VOIDED), path: "/factors?view=list&day=2027-01-12" });
  await table();
  fireEvent.change(chooser(), { target: { value: "2027-01-05" } });
  expect(screen.getByLabelText("地址").textContent).toBe("?view=list");
});

test("the focus stays on the day chooser while another day is read, and afterwards", async () => {
  open();
  await table();
  chooser().focus();
  fireEvent.change(chooser(), { target: { value: "2027-01-05" } });
  expect(document.activeElement).toBe(chooser());
  expect(chooser().value).toBe("2027-01-05");
  await table();
  expect(document.activeElement).toBe(chooser());
});

test("an open breakdown is a box with the stock's name in its heading, closed by a button at either end", async () => {
  open();
  await table();
  fireEvent.click(screen.getByRole("button", { name: "分数构成：样本1" }));
  const box = await screen.findByRole("region", { name: "样本1（600001.SH）的分数构成" });
  const end = await within(box).findByRole("button", { name: "收起分数构成：样本1" });
  fireEvent.click(end);
  expect(screen.queryByRole("region", { name: /的分数构成/ })).toBeNull();
  expect(document.activeElement).toBe(screen.getByRole("button", { name: "分数构成：样本1" }));
});

const many = (count: number): EveningList => evening({ list: { ...evening().list!, rows: Array.from({ length: count }, (_, at) => stock(at, { symbol: `${600000 + at}.SH`, name: `样本${at}` })) } });

test.each([["desk", 1400], ["phone", 360]])("fifty rows at first, then fifty more; search, industry and order work on all (%s)", async (_name, width) => {
  const spy = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(width);
  open({ data: many(120) });
  const rows = (): number => screen.getAllByRole("link").filter((one) => one.getAttribute("href")?.startsWith("/stock-replay")).length;
  await screen.findByText("120 只，其中 60 只是新进的；显示前 50 只。");
  expect(rows()).toBe(50);
  fireEvent.click(screen.getByRole("button", { name: "再显示 50 只" }));
  expect(rows()).toBe(100);
  fireEvent.click(screen.getByRole("button", { name: "再显示 20 只" }));
  expect(rows()).toBe(120);
  expect(screen.queryByRole("button", { name: /^再显示/ })).toBeNull();
  fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: "样本119" } });
  expect(rows()).toBe(1);
  spy.mockRestore();
});

test("search, industry and order stand in the address and come back with it", async () => {
  open();
  await table();
  fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: "样本" } });
  fireEvent.change(screen.getByRole("combobox", { name: "行业" }), { target: { value: "银行" } });
  fireEvent.change(screen.getByRole("combobox", { name: "排序" }), { target: { value: "gru" } });
  const address = screen.getByLabelText("地址").textContent ?? "";
  expect(Object.fromEntries(new URLSearchParams(address))).toEqual({ view: "list", find: "样本", industry: "银行", order: "gru" });
  cleanup();
  open({ path: `/factors${address}` });
  await table();
  expect((screen.getByRole("searchbox", { name: "查找股票" }) as HTMLInputElement).value).toBe("样本");
  expect(await names()).toEqual(["样本3", "样本1"]);
});

test("the breakdown holds the row that is the same for every stock, under a name of its own", async () => {
  open();
  await table();
  fireEvent.click(screen.getByRole("button", { name: "分数构成：样本0" }));
  expect(await screen.findByText("对所有股票都一样的部分")).toBeTruthy();
});

test("what the command says beside a finished list stands under a heading of its own, without repeating the list's sentences", async () => {
  open({ data: evening({}, { state: "listed", why: [WHY, evening().list!.marks[0]] }) });
  await table();
  expect(screen.getByRole("heading", { name: "这一晚还要知道的" })).toBeTruthy();
  expect(text().split(WHY.zh).length).toBe(2);
  expect(text().split("分钟线不全。").length).toBe(2);
});

test("a list being computed a second time is said to be made, above it", async () => {
  open({ data: evening({}, { state: "collecting", step: pair("把名单重算一遍核对", "computing the list again") }) });
  await table();
  expect(text()).toContain("2027-01-12 晚上的名单已生成，正在再算一遍核对；现在这一步：把名单重算一遍核对。");
});

test("a command that has stopped is not “at work”", () => {
  const said = line({}, { state: "halted", day: "2027-01-19", at: "2027-01-19T18:00:00+08:00" });
  expect(said).toContain("程序已经停下（2027-01-19 那一晚），最后一次报告在 2027-01-19 18:00（北京时间）；再运行同一条命令即可继续。");
  expect(said).not.toContain("下一份名单按计划在 2027-01-19");
});

test("a long list of codes is cut", async () => {
  const codes = Array.from({ length: 30 }, (_, at) => `${600100 + at}.SH`).join("、");
  open({ data: evening({ since: [later("none", "2027-01-19", [pair(`没有数据的股票：${codes}。`, "x")])] }, { state: "noList", day: "2027-01-19" }) });
  await table();
  expect(text()).toContain("600119.SH 等 30 只。");
  expect(text()).not.toContain("600120.SH");
});

test("a broken ledger and a day asked for: no chooser without a choice", async () => {
  open({ data: evening({ state: "unreadable", broken: "ledger", list: null, days: [], newest: null }), path: "/factors?view=list&day=2027-01-05" });
  await screen.findByText("名单的记录互相对不上", { exact: false });
  expect(screen.queryByRole("combobox")).toBeNull();
});

test.each([["PASS"], ["FAIL"]] as const)("conditions not met are listed under “effective” alone, not under %s", async (verdict) => {
  open({ result: { ...(RESULT as object), verdict, standing: verdict === "PASS" ? "passed" : "failed" } as ModelResult });
  await table();
  await screen.findByText(verdict === "PASS" ? REACHED : CLOSED);
  expect(text()).not.toContain("最差一年：");
});

test("with no next list day, collecting on another day names none", () => {
  expect(line({ calendar: "ends", nextListDay: null }, { state: "collecting", day: "2027-01-15", listDay: false })).toBe("2027-01-15 的数据正在收集。交易日历到这里就结束了，之后没有名单日。");
});

test("the result box: the fixed sentence, then the goal with what was missed and the excess, the sentence for all and the register's limits", async () => {
  open();
  await table();
  await screen.findByText("限制甲");
  const order = [EFFECTIVE, "目标没有达到：2 项条件里有 1 项没有达到：最差一年（34%）。", "扣除成本后每年比等权组合多", "这不是买卖建议", "限制甲"].map((one) => text().indexOf(one));
  expect(order.every((at) => at >= 0)).toBe(true);
  expect([...order].sort((a, b) => a - b)).toEqual(order);
});

test("a void evening that had no list is said to be void and to have had none", async () => {
  open({ data: evening({ ...VOIDED, since: [later("void", "2027-01-12", [AGAIN])] }) });
  await table();
  expect(text()).toContain("2027-01-12 晚上已作废；这一晚本来也没有名单。第二遍的分数不同。下面是 2027-01-05 的旧名单。");
});

test.each([["stale" as const, "2027-01-12"], ["missing" as const, null]])(
  "a list evening that left no record (status %s): no list was made, and no reason is known; not that the status is old", async (state, day) => {
    open({ data: evening({ since: [later("unrecorded")] }, { state, day }) });
    await table();
    expect(notice()).toBe("2027-01-19 晚上没有生成名单。记录里没有写原因。下面是 2027-01-12 的旧名单。");
    expect(text()).not.toContain("运行状态的记录是旧的");
  });

test("of several evenings after the list, the newest speaks and every void one after it", () => {
  const said = line({ since: [later("unrecorded", "2027-02-02"), later("kept", "2027-01-26"), later("void", "2027-01-19", [AGAIN])] }, { state: "stale" });
  expect(said).toContain("2027-02-02 晚上没有生成名单。记录里没有写原因。");
  expect(said).not.toContain("2027-01-26 晚上没有生成名单");
  expect(said).toContain("2027-01-19 晚上已作废；这一晚本来也没有名单。");
  expect(said).not.toContain("运行状态的记录是旧的");
});

test("the command's notes of another evening do not stand on a finished one, nor on one chosen by hand", () => {
  const given = (status: Partial<EveningList["status"]>) => eveningLine(evening({}, { why: [WHY], ...status }), true).also;
  expect(given({ state: "listed", day: "2027-01-12" })).toEqual([WHY.zh]);
  expect(given({ state: "listed", day: "2027-01-05" })).toEqual([]);
});

test("the heading and the controls of the list come before what is to be known of it, and that before the rows", async () => {
  open();
  const rows = await table();
  const title = screen.getByRole("heading", { name: "2027-01-12 晚上的名单" });
  const search = screen.getByRole("searchbox", { name: "查找股票" });
  const marks = screen.getByText("看这份名单要记住：");
  const count = screen.getByText("4 只，其中 2 只是新进的。");
  const how = screen.getByText("怎样读这张表");
  const notes = screen.getByText("这一晚的说明");
  for (const [first, then] of [[title, screen.getByRole("combobox", { name: "看哪一天的名单" })], [search, count], [count, marks], [marks, how], [how, rows], [rows, notes]]) {
    expect(first.compareDocumentPosition(then) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  }
});

test("only the new ones, from a box that stands in the address", async () => {
  open();
  await table();
  fireEvent.click(screen.getByRole("checkbox", { name: "只看新进" }));
  expect(await names()).toEqual(["样本0", "样本2"]);
  expect(text()).toContain("符合的有 2 只（名单共 4 只）。");
  expect(screen.getByLabelText("地址").textContent).toBe("?view=list&new=1");
});

test("a card gives all four places", async () => {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(360);
  open();
  expect(await screen.findByText("岭回归 前 1% · LightGBM 前 20% · 前馈网络 前 70% · GRU 前 50%")).toBeTruthy();
  vi.restoreAllMocks();
});

const LINES = [
  "岭回归：加分最多的是公司财报，没有减分的组。", "LightGBM：没有加分的组，减分最多的是公司财报。",
  "前馈网络：加分最多的是市场状态，没有减分的组。", "GRU：没有加分的组，减分最多的是最近 60 天的价量走势。",
];

test("opened parts: of several groups the largest is named on each side, and a group of zero on none", async () => {
  const ridge = (groupId: string, contribution: number) => ({ learner: "ridge" as const, groupId, contribution });
  open({ parts: [ridge("company", 0.01), ridge("published", 0.03), ridge("intraday", -0.02), ridge("flows", -0.05), ridge("own", 0), ridge("same", -0.9)] });
  await table();
  fireEvent.click(screen.getByRole("button", { name: "分数构成：样本1" }));
  const box = await screen.findByRole("region", { name: "样本1（600001.SH）的分数构成" });
  await within(box).findByRole("table");
  expect(within(box).getAllByRole("listitem").map((one) => one.textContent)).toEqual(["岭回归：加分最多的是公开研究里的价量与风险指标，减分最多的是资金与持有人。"]);
  // no group of flags among the parts: nothing is said about them
  expect(box.textContent).not.toContain("缺数标记只说明");
});

test("opened parts: one line for each method first, naming no group of zero and never the row for all stocks", async () => {
  open();
  await table();
  fireEvent.click(screen.getByRole("button", { name: "分数构成：样本1" }));
  const box = await screen.findByRole("region", { name: "样本1（600001.SH）的分数构成" });
  await within(box).findByRole("table");
  const lines = within(box).getAllByRole("listitem").map((one) => one.textContent ?? "");
  expect(lines).toEqual(LINES);
  expect(lines.join("")).not.toContain("对所有股票都一样");
});

const AGAIN_ONCE = "2027-01-19 晚上的名单只算过一遍，第二遍还没有做成；两遍相同以后才展示。";
const BY_ITSELF = "程序下次运行时会自动再算，最晚到下一个名单日的 22:00（北京时间）；到时仍没有算成，这一份作废。你不用做什么。";

test("a list computed once: the notice says so and nothing else of it, beside the last list that two computations confirmed", async () => {
  open({ data: evening({ since: [later("once", "2027-01-19", [], true)], newest: { day: "2027-01-19", verdict: "once", holds: true } }, { state: "listed", day: "2027-01-19", why: [WHY] }) });
  await table();
  expect(notice()).toBe(`${AGAIN_ONCE}${BY_ITSELF}下面是 2027-01-12 的旧名单。`);
  expect(text()).not.toContain(WHY.zh);
  expect([...chooser().options].map((one) => one.value)).toEqual(["2027-01-12", "2027-01-05"]);
});

test("while the second computation runs it is said to run, without a reason of its own", () => {
  const said = line({ since: [later("once", "2027-01-19", [], true)] }, { state: "collecting", day: "2027-01-19", why: [WHY] });
  expect(said).toContain("2027-01-19 晚上的名单已生成，正在再算一遍核对。");
  expect(said).not.toContain("晚上的名单正在做");
});

test("a list that no second computation confirmed in time is void, and why is said", async () => {
  expect(line({ since: [later("void", "2027-01-19", [], true)] })).toContain("2027-01-19 的名单已作废。第二遍到下一个信号日 22:00（北京时间）仍没有做成，按作废处理。");
  open({ data: evening({ void: ["2027-01-19"], voided: { day: "2027-01-19", why: null, hadList: true }, since: [] }), path: "/factors?view=list&day=2027-01-19" });
  await table();
  expect(notice()).toContain("2027-01-19 的名单已作废。第二遍到下一个信号日 22:00（北京时间）仍没有做成，按作废处理。");
});

test("the model's age stands beside the list above the controls, in sight and in no fold", async () => {
  open();
  await table();
  const age = screen.getByText(MODEL_AGE);
  expect(age.closest("details")).toBeNull();
  expect(age.compareDocumentPosition(screen.getByRole("searchbox", { name: "查找股票" })) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
});

test("every opened breakdown has the sentence on contributions beside them, once", async () => {
  open();
  await table();
  expect(text()).not.toContain(ON_PARTS);
  for (const name of ["样本0", "样本1"]) {
    fireEvent.click(screen.getByRole("button", { name: `分数构成：${name}` }));
    const box = await screen.findByRole("region", { name: new RegExp(`^${name}（`) });
    await within(box).findByRole("table");
    expect(box.textContent?.split(ON_PARTS).length).toBe(2);
    expect(within(box).getByText(ON_PARTS).closest("details")).toBeNull();
    expect(box.textContent).not.toContain("不能相加，");
  }
});

const withKept = (count = 4): EveningList => evening({ list: { ...evening().list!, rows: [keptStock(0), ...Array.from({ length: count - 1 }, (_, at) => stock(at + 1))] } });
const KEPT_WORDS = "保留：除权变动还没有查明，不是按得分选的。它在上一份名单里。今晚它的除权除息数字没能核对清楚，模型没有给它打分，所以照旧留着；这不表示看好它。";

test("a kept stock has no number and no breakdown, says in its row why it is there, and the count line names it", async () => {
  open({ data: withKept() });
  const rows = within(await table()).getAllByRole("row").slice(1);
  expect(await names()).toEqual(["样本1", "样本2", "样本3", "样本0"]);
  expect(within(rows[3]).getAllByRole("cell").map((cell) => cell.textContent)).toEqual(["保留的", "—", "—", "电子", "小", "—", "—", "—", "—", ""]);
  expect(rows[4].textContent).toBe(KEPT_WORDS);
  expect(screen.queryByRole("button", { name: "分数构成：样本0" })).toBeNull();
  const count = screen.getByRole("button", { name: "样本0（600000.SH）" }).closest("p");
  expect(count?.textContent).toBe("4 只，其中 1 只是新进的。名单里有 1 只是保留的，排在最后：样本0（600000.SH）。");
});

test.each(["symbol", "industry", "size", "fresh", "ridge", "gru"])("in the order %s a kept stock stands last", async (order) => {
  open({ data: withKept(), path: `/factors?view=list&order=${order}` });
  expect((await names()).at(-1)).toBe("样本0");
});

test("a kept stock is not among the new ones, and a search finds it and says that it is kept", async () => {
  open({ data: withKept() });
  await table();
  fireEvent.click(screen.getByRole("checkbox", { name: "只看新进" }));
  expect(await names()).not.toContain("样本0");
  fireEvent.click(screen.getByRole("checkbox", { name: "只看新进" }));
  fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: "样本0" } });
  expect(await names()).toEqual(["样本0"]);
  expect(within(await table()).getAllByRole("row")[1].textContent).toContain("保留的");
  // while something is sought or filtered, the count line speaks of that only
  expect(text()).not.toContain("只是保留的");
});

test("the kept stock's name in the count line puts its code into the search, and its row is the one shown", async () => {
  open({ data: withKept() });
  await table();
  fireEvent.click(screen.getByRole("button", { name: "样本0（600000.SH）" }));
  expect((screen.getByRole("searchbox", { name: "查找股票" }) as HTMLInputElement).value).toBe("600000.SH");
  expect(screen.getByLabelText("地址").textContent).toBe("?view=list&find=600000.SH");
  expect(await names()).toEqual(["样本0"]);
  for (const filter of [["行业", "电子"]]) {
    fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: "" } });
    expect(text()).toContain("只是保留的");
    fireEvent.change(screen.getByRole("combobox", { name: filter[0] }), { target: { value: filter[1] } });
    expect(text()).not.toContain("只是保留的");
  }
});

test("on a narrow pane a kept card says so, with no place, score or places of the methods", async () => {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(360);
  open({ data: withKept() });
  await screen.findByRole("list", { name: "名单上的股票" });
  const card = screen.getAllByRole("listitem").find((one) => one.textContent?.includes("600000.SH") && one.closest("ul")?.getAttribute("aria-label") === "名单上的股票");
  expect(card?.textContent).toBe(`样本0 600000.SH 保留的 · 电子 · 市值档：小${KEPT_WORDS}`);
  vi.restoreAllMocks();
});

test("with no kept stock the count line says nothing of it", async () => {
  open();
  await table();
  expect(text()).not.toContain("只是保留的");
});

const follows = (first: HTMLElement, then: HTMLElement): boolean => Boolean(first.compareDocumentPosition(then) & Node.DOCUMENT_POSITION_FOLLOWING);
const fold = (name: string): HTMLDetailsElement => screen.getByText(name, { selector: "summary" }).closest("details") as HTMLDetailsElement;

test("how to read the table stands closed above it; what belongs to the evening stands below it", async () => {
  open();
  const rows = await table();
  const how = fold("怎样读这张表");
  const evening_ = fold("这一晚的说明");
  expect([how.open, evening_.open]).toEqual([false, false]);
  expect(follows(how, rows)).toBe(true);
  expect(follows(rows, evening_)).toBe(true);
  expect(follows(screen.getByText("分钟线不全。", { exact: false }), how)).toBe(true);
  for (const said of ["分数：四种方法给出的名次的平均", "名次和“前 x%”", "市值档：小、中、大", "新进：2027-01-05 的名单上没有。", "保留：上一份名单里的股票", "岭回归：把各个数乘上系数再相加的线性方法；LightGBM：许多棵决策树；前馈网络：小型神经网络；GRU：只读最近 60 天走势的神经网络。四种方法各排一次名次，分数是四个名次的平均。"]) expect(how.textContent).toContain(said);
  for (const said of ["缺的数据（没有多到不能打分）", "一项公告缺。", "供应商晚录的增减持未计入。", "当晚打分 3000 只股票。"]) expect(evening_.textContent).toContain(said);
  expect(how.textContent).not.toContain("一项公告缺。");
});

test("a first list has no column, box, order or words for what is new", async () => {
  const data = evening({ days: ["2027-01-12"] });
  open({ data: { ...data, list: data.list && { ...data.list, before: null } }, path: "/factors?view=list&order=fresh&new=1" });
  const headers = within(await table()).getAllByRole("columnheader").map((cell) => cell.textContent);
  expect(headers).not.toContain("新进");
  expect(screen.queryByRole("checkbox")).toBeNull();
  const order = screen.getByRole("combobox", { name: "排序" }) as HTMLSelectElement;
  expect([...order.options].map((one) => one.textContent)).not.toContain("新进的在前");
  expect(order.value).toBe("place");
  expect(await names()).toHaveLength(4);
  expect(text()).not.toContain("的名单上没有");
  expect(text()).not.toContain("保留：上一份");
});

test("the size is one word everywhere", async () => {
  open();
  await table();
  expect([...(screen.getByRole("combobox", { name: "排序" }) as HTMLSelectElement).options].map((one) => one.textContent)).toContain("市值档：小在前，档内按名次");
  expect(text()).not.toContain("市值组");
});

test.each(["600001", "sh600001", "SH600001", "600001.sh", "样 本1", "样本１"])("search finds a stock typed as %s", async (typed) => {
  open({ data: evening({ list: { ...evening().list!, rows: [stock(0), stock(1, { name: "样 本1" })] } }) });
  await table();
  fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: typed } });
  expect(await names()).toEqual(["样 本1"]);
});

test("a code with the wrong exchange finds nothing", async () => {
  open();
  await table();
  fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: "sz600001" } });
  expect(screen.getByText("没有符合的股票。")).toBeTruthy();
});

test.each([["desk", 1400], ["phone", 360]])("after more rows the focus goes to the first of them (%s)", async (_name, width) => {
  const spy = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(width);
  open({ data: many(120) });
  await screen.findByText("120 只，其中 60 只是新进的；显示前 50 只。");
  fireEvent.click(screen.getByRole("button", { name: "再显示 50 只" }));
  expect(document.activeElement?.textContent).toBe("样本50");
  fireEvent.click(screen.getByRole("button", { name: "再显示 20 只" }));
  expect(document.activeElement?.textContent).toBe("样本100");
  spy.mockRestore();
});

test("Escape inside the opened parts closes them and goes back to their button", async () => {
  open();
  await table();
  const button = screen.getByRole("button", { name: "分数构成：样本1" });
  fireEvent.click(button);
  const box = await screen.findByRole("region", { name: "样本1（600001.SH）的分数构成" });
  fireEvent.keyDown(within(box).getByRole("heading"), { key: "Enter" });
  expect(screen.getByRole("region", { name: /的分数构成/ })).toBeTruthy();
  fireEvent.keyDown(within(box).getByRole("heading"), { key: "Escape" });
  expect(screen.queryByRole("region", { name: /的分数构成/ })).toBeNull();
  expect(document.activeElement).toBe(button);
});

test("the opened parts say what the flags are, and how the numbers are calculated without a programmer's word", async () => {
  open({ parts: [{ learner: "ridge" as const, groupId: "flags", contribution: 0.02 }] });
  await table();
  fireEvent.click(screen.getByRole("button", { name: "分数构成：样本1" }));
  const box = await screen.findByRole("region", { name: "样本1（600001.SH）的分数构成" });
  await within(box).findByRole("table");
  expect(box.textContent).toContain("岭回归：加分最多的是缺数标记，没有减分的组。");
  expect(box.textContent).toContain("缺数标记只说明哪些输入当天没有数，这里看不出是哪几个。");
  expect(within(box).getByText("这些数是怎么算的", { selector: "summary" })).toBeTruthy();
  expect(box.textContent).not.toMatch(/SHAP|一无所知/);
});

test("the result's heading, its goal and the one missed condition are one line, under the fixed sentence", async () => {
  open();
  await table();
  const heading = await screen.findByRole("heading", { name: /^登记检验的结论/ });
  const line = heading.parentElement as HTMLElement;
  expect(line.textContent).toContain("目标没有达到：2 项条件里有 1 项没有达到：最差一年（34%）。");
  expect(line.textContent).toContain("扣除成本后每年比等权组合多 7.50");
  expect(follows(screen.getByText(EFFECTIVE), heading)).toBe(true);
});

test("more than two missed conditions, or one nobody could judge, stay a list", async () => {
  const conditions = (passed: Array<boolean | null>) => passed.map((one, at) => ({ id: `c${at}`, label: `条件${at}`, passed: one, measured: `${at}%` }));
  for (const [given, inLine] of [[[false, false, true], true], [[false, false, false], false], [[false, null, true], false]] as const) {
    open({ result: { ...(RESULT as object), conditions: conditions([...given]) } as ModelResult });
    await table();
    const heading = await screen.findByRole("heading", { name: /^登记检验的结论/ });
    expect(screen.queryByText("条件0：没有达到（0%）") === null).toBe(inLine);
    expect((heading.parentElement?.textContent ?? "").includes("条件0（0%）；条件1（1%）")).toBe(inLine);
    cleanup();
  }
});

test("the auditor's estimate stands in the line of the limits, and only where the register has one", async () => {
  open({ later: { low: 5, high: 7 } });
  expect(await screen.findByText("登记写明的限制（2 条）；审计估计（不是检验）：以后更可能每年多 5 至 7 个百分点", { selector: "summary" })).toBeTruthy();
  cleanup();
  open();
  expect(await screen.findByText("登记写明的限制（2 条）", { selector: "summary" })).toBeTruthy();
});

test("a void evening says which list the next one takes for the one before, or that it starts from nothing", async () => {
  open({ data: evening({ ...VOIDED, days: [], list: null }) });
  expect(await screen.findByText("下一份从没有持仓开始。第一次的结果只留作查原因，不要使用。", { exact: false })).toBeTruthy();
  cleanup();
  // an evening that had no list has no first result either, and the start page says neither
  open({ data: evening({ ...VOIDED, since: [later("void", "2027-01-12", [AGAIN], false)] }) });
  await table();
  expect(text()).not.toContain("不要使用");
  cleanup();
  open({ data: evening(VOIDED), path: "/" });
  expect(await screen.findByText("2027-01-12 的名单已作废。", { exact: false })).toBeTruthy();
  expect(text()).not.toContain("不要使用");
});

test("every heading of the table stands over its own cells, the column ahead of the name too", async () => {
  open();
  await table();
  const [head, row] = [...(await table()).querySelectorAll("tr")];
  const under = Object.fromEntries([...head.children].map((cell, at) => [cell.textContent, row.children[at]?.textContent]));
  expect(head.children.length).toBe(row.children.length);
  expect(under).toEqual({ "名次": "1", "股票名称": "样本0600000.SH", "分数构成": "分数构成", "分数": "0.400", "行业": "电子", "市值档": "小", "岭回归": "前 1%", "LightGBM": "前 20%", "前馈网络": "前 70%", "GRU": "前 50%", "新进": "新进" });
});

test("the sentence on the model's age stands only beside a list of the model that it names", async () => {
  const data = evening();
  open({ data: { ...data, list: data.list && { ...data.list, lastTraining: "2025-12-05" } } });
  await table();
  expect(screen.queryByText(MODEL_AGE, { selector: ".evening-age" })).toBeNull();
  expect(document.querySelector(".evening-age")).toBeNull();
  // what the program wrote with that list comes through among the notes of the evening
  expect(fold("这一晚的说明").textContent).toContain(MODEL_AGE);
  cleanup();
  open();
  await table();
  expect(screen.getByText(MODEL_AGE, { selector: ".evening-age" })).toBeTruthy();
  expect(fold("这一晚的说明").textContent).not.toContain(MODEL_AGE);
});

test.each([["desk", 1400], ["phone", 360]])("the sentence on the rounding stands once, under the table and in no fold, only where the list's own words hold it (%s)", async (_name, width) => {
  const spy = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(width);
  expect(ROUNDED.zh).toBe(ROUNDING);
  open();
  const rows = await screen.findByRole(width < 600 ? "list" : "table", { name: "名单上的股票" });
  const line = screen.getByText(ROUNDING);
  expect(line.closest("details")).toBeNull();
  expect(follows(rows, line)).toBe(true);
  expect(follows(line, fold("这一晚的说明"))).toBe(true);
  expect(text().split(ROUNDING).length).toBe(2);
  cleanup();
  const data = evening();
  open({ data: { ...data, list: data.list && { ...data.list, said: data.list.said.filter((one) => one.zh !== ROUNDING) } } });
  await screen.findByRole(width < 600 ? "list" : "table", { name: "名单上的股票" });
  expect(text()).not.toContain(ROUNDING);
  spy.mockRestore();
});
