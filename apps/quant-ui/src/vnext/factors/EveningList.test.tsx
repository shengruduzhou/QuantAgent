import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { EveningList, ModelResult } from "../../api/types";
import { FactorCenterPage } from "../../pages/FactorCenterPage";
import { CONTRIBUTIONS, evening, NOTHING, pair, RESULT } from "../../test/evening";
import { REGISTER } from "../../test/register";
import { HybridLine } from "../dashboard/HybridLine";
import { topShare } from "./EveningList";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const Address = (): JSX.Element => <output aria-label="地址">{useLocation().search}</output>;

function open({ data = evening(), result = RESULT, path = "/factors?view=list", fails = "" }: { data?: EveningList; result?: ModelResult | null; path?: string; fails?: string } = {}): ReturnType<typeof vi.fn> {
  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (fails && url.includes(fails)) return new Response("{}", { status: 503 });
    const answer = url.includes("/contributions") ? CONTRIBUTIONS : url.includes("/factors/evening-list") ? data : url.includes("/factors/model-result") ? result : url.includes("/register") ? REGISTER : null;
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

test("the share from the top", () => {
  expect([0.5, 0.495, 0.49, 0.489, 0, -0.5].map(topShare)).toEqual([1, 1, 1, 2, 50, 100]);
});

test("a list: the verdict and what it did not pass, then the day, the counts, the marks and the next one", async () => {
  open();
  await table();
  expect(await screen.findByText("开发期大于零，未过的闸门如下，不是独立证实。")).toBeTruthy();
  expect(text()).toContain("最差一年：没有达到（34%）");
  expect(text()).not.toContain("区间下端高于 0：");
  expect(text()).toContain("扣除成本后每年比等权组合多 7.50 个百分点（95% 区间 +1.25 到 +13.50）");
  expect(screen.getByRole("heading", { name: "2027-01-12 晚上的名单" })).toBeTruthy();
  expect(text()).toContain("4 只股票，其中 2 只是新进的（2027-01-05 的名单上没有）。");
  expect(text()).toContain("下一份名单在 2027-01-19 晚上生成。");
  for (const said of ["分钟线不全。", "一项公告缺。", "供应商晚录的增减持未计入。", "当晚打分 3000 只股票；模型只学到 2025-08-22。"]) expect(text()).toContain(said);
  // said once, though the program sends it with the list as well
  expect(text().split("不是交易建议").length).toBe(2);
  expect(text()).toContain("这不是分数最高的那些股票");
  // The verdict stands above the list.
  expect(text().indexOf("开发期大于零")).toBeLessThan(text().indexOf("晚上的名单"));
});

test("a verdict that is not “effective” has no sentence for it, and the warning against advice stays", async () => {
  open({ result: { ...(RESULT as object), verdict: "CANNOT TELL", standing: "failed", inconclusive: true } as ModelResult });
  await table();
  expect(await screen.findByText("未通过，无法判定")).toBeTruthy();
  expect(text()).not.toContain("开发期大于零");
  expect(text()).toContain("不是交易建议");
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
  expect(text()).toContain("显示 1 只，名单共 4 只。");
  fireEvent.change(screen.getByRole("searchbox", { name: "查找股票" }), { target: { value: "没有这只" } });
  expect(screen.getByText("没有符合的股票。")).toBeTruthy();
  const counts = screen.getByRole("table", { name: "各行业有几只" });
  expect(within(counts).getAllByRole("row").map((row) => row.textContent)).toEqual(["行业只数", "电子2", "银行2"]);
  expect(screen.queryByRole("button", { name: /下单|导出|买入|卖出/ })).toBeNull();
  for (const word of ["价格", "收益率", "胜率", "市值（"]) expect(text()).not.toContain(word);
});

test("the contributions open under their row from the keyboard's button, group by learner, never summed", async () => {
  const fetch = open();
  await table();
  const button = screen.getByRole("button", { name: "样本1 的分数构成" });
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
  fireEvent.click(button);
  expect(screen.queryByRole("table", { name: "各组输入对每种方法的贡献" })).toBeNull();
});

test("contributions that cannot be read say so", async () => {
  open({ fails: "/contributions" });
  await table();
  fireEvent.click(screen.getByRole("button", { name: "样本0 的分数构成" }));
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
const states: Array<[string, Partial<EveningList>, Partial<EveningList["status"]>, string[]]> = [
  ["nothing yet", NOTHING, { state: "missing", day: null }, ["还没有名单。第一份最早在 2027-01-19 晚上生成。"]],
  ["being collected", {}, { state: "collecting", day: "2027-01-19" }, ["2027-01-19 晚上的名单正在做：在取数据、算模型要的指标。"]],
  ["refused for now", {}, { state: "refused", day: "2027-01-19", why: [WHY], nextTry: "2027-01-19T22:40:00+08:00" }, ["2027-01-19 晚上暂时不能打分，2027-01-19 22:40（北京时间）再试一次。", WHY.zh]],
  ["no list that evening", {}, { state: "noList", day: "2027-01-19", why: [WHY] }, ["2027-01-19 晚上结束时没有名单，沿用上一份。", WHY.zh, "下一份名单在"]],
  ["none within the limits", { newest: { day: "2027-01-19", verdict: "kept" } }, { state: "kept", day: "2027-01-19" }, ["2027-01-19 晚上在限制内排不出名单，沿用上一份。"]],
  ["stopped", {}, { state: "stopped", day: "2027-01-19", step: pair("取分钟线", "minute bars"), why: [WHY] }, ["2027-01-19 晚上程序出错停了，停在：取分钟线。", WHY.zh]],
  ["a torn status", {}, { state: "torn" }, ["运行状态的记录读不了，现在在做什么不知道。", "下一份名单在 2027-01-19 晚上生成。"]],
  ["an old status", {}, { state: "stale" }, ["运行状态的记录是旧的（写于 2027-01-12 23:00（北京时间）），之后做了什么不知道。"]],
  ["no status beside a list", {}, { state: "missing" }, ["没有运行状态的记录。"]],
  ["files that do not match", { state: "unreadable", broken: "files", list: null }, {}, ["这一晚的文件和记录的指纹对不上，一行也不显示。", "runtime/paper/hybrid_evening"]],
  ["a broken record", { state: "unreadable", broken: "ledger", list: null, days: [], newest: null }, {}, ["名单的记录对不上（被改过、写断了或缺了几行），一份名单也不显示。"]],
];

test.each(states)("%s has its own words", async (_name, data, status, words) => {
  open({ data: evening(data, status) });
  expect(await screen.findByText(words[0], { exact: false })).toBeTruthy();
  for (const word of words) expect(text()).toContain(word);
  expect(screen.queryByRole("table", { name: "名单上的股票" }) === null).toBe(data.list === null);
});

test.each(states)("the start page says it too: %s", async (_name, data, status, words) => {
  open({ data: evening(data, status), path: "/" });
  expect(await screen.findByRole("link", { name: "看晚间名单" })).toBeTruthy();
  expect(text()).toContain(words[0]);
  expect(text().includes("最近一份名单：2027-01-12，4 只。")).toBe(data.list !== null);
});

test("the first list has nothing to compare with", async () => {
  const data = evening({ days: ["2027-01-12"] });
  open({ data: { ...data, list: data.list && { ...data.list, before: null, marks: [] } } });
  await table();
  expect(text()).toContain("4 只股票。这是第一份名单，没有上一份可比。");
  expect(text()).toContain("这份名单没有要特别标明的事。");
  expect(screen.queryByRole("combobox", { name: "看哪一天的名单" })).toBeNull();
});

test("when the server cannot be asked the page says so", async () => {
  open({ fails: "/factors/evening-list" });
  expect(await screen.findByText("读不到晚间名单")).toBeTruthy();
});
