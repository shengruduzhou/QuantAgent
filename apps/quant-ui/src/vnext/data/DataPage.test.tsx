import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, test, vi } from "vitest";
import type { CleanupAnalysis, DataCoverage, FileIndex, RuntimeFile } from "../../api/data";
import type { DataSources, SourceCheck } from "../../api/sources";
import type { JobSummary } from "../../api/types";
import { farBelow } from "../../test/farBelow";
import { operationsHealth } from "../../test/operationsHealth";
import { REGISTER } from "../../test/register";
import { JOB } from "../../test/run";
import { SOURCES } from "../../test/sources";
import { DataPage } from "./DataPage";
import { keyColumns } from "./Coverage";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const file = (name: string, change: Partial<RuntimeFile> = {}): RuntimeFile => ({
  id: name, kind: "dataset", name, path: `runtime/data/x/${name}`, sizeBytes: 2_048, modifiedAt: "2026-12-22T21:00:00+00:00", rows: null, dateStart: null, dateEnd: null,
  validationStatus: "unverified", manifestPath: null, producer: null, upstreamPaths: [], issues: [], fileCount: 1, ...change,
});
const index = (items: RuntimeFile[], change: Partial<FileIndex> = {}): FileIndex => ({
  items, total: items.length, page: 1, pageSize: 100, hasNext: false, kinds: { dataset: items.length }, indexedAt: "2026-12-23T01:00:00+00:00", refreshing: false, refreshFailed: false, ...change,
});
const COVERAGE: DataCoverage = {
  path: "runtime/panel.parquet", rows: 15_643_372, unreadableRows: 0, symbolCount: 3_872, lastDaySymbols: 3_632, dateStart: "1999-11-10", dateEnd: "2026-12-21", lastDayRows: 3_635, typicalDayRows: 3_637,
  duplicateKeys: 0, missingSessions: { count: 119, first: "2000-05-08", latest: ["2016-03-10", "2016-03-09"] }, closedDays: { count: 0, first: null, latest: [] }, calendarIssue: null,
};
const CLEANUP: CleanupAnalysis = {
  runtimeSizeBytes: 103_000_000_000, diskFreeBytes: 160, diskTotalBytes: 1_000, usage: [{ path: "runtime/data/v7", sizeBytes: 66_000_000_000 }],
  candidates: [
    { id: "a", label: "测试程序登记的模型", reason: "目录已经不在了。", fileCount: 631, sizeBytes: 875_725, directory: "runtime/models/v7_alpha/registry" },
    { id: "b", label: "旧的训练数据集", reason: "没有代码再读它。", fileCount: 2, sizeBytes: 8_906_960_682, directory: "runtime/data/v7/gold/training_dataset" },
  ],
};
const TABLE = { columns: [{ name: "symbol", dtype: "String" }, { name: "trade_date", dtype: "Datetime" }, { name: "close", dtype: "Float64" }], rows: [{ symbol: "000001.SZ", trade_date: "2026-12-21T00:00:00", close: null }] };

type Answer = unknown | ((url: URL, body: unknown) => unknown);

function open(path: string, routes: Record<string, Answer>): ReturnType<typeof vi.fn> {
  const known: Record<string, Answer> = { "/jobs": [], "/connections": [], "/operations/health": operationsHealth(), "/register": REGISTER, ...routes };
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input));
    const route = Object.keys(known).sort((left, right) => right.length - left.length).find((key) => url.pathname.includes(key));
    const answer = route ? known[route] : null;
    const data = typeof answer === "function" ? (answer as (url: URL, body: unknown) => unknown)(url, init?.body ? JSON.parse(String(init.body)) : undefined) : answer;
    return data instanceof Response ? data : new Response(JSON.stringify({ status: "ready", data, issues: [] }), { headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("EventSource", class { addEventListener(): void {} close(): void {} });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}><main className="pane" style={{ overflowY: "auto" }}><DataPage /></main></MemoryRouter>
    </QueryClientProvider>,
  );
  return fetchMock;
}

test("a dataset that a person has to fetch comes with the whole command", async () => {
  const health = operationsHealth();
  const command = "cd /srv/quant && AI_quant_venv/bin/python3 scripts/u0_eod_snapshot.py capture --allow-network";
  open("/runtime?view=data&dataset=market_panel", { "/operations/health": { ...health, datasets: health.datasets.map((item) => (item.id === "market_panel" ? { ...item, command } : item)) } });
  const inspector = await screen.findByRole("complementary", { name: "选中的数据集" });
  expect(within(inspector).getByRole("button", { name: "复制" }).closest(".atlas-command")?.querySelector("code")?.textContent).toBe(command);
});

const calls = (fetchMock: ReturnType<typeof vi.fn>, path: string): string[] => fetchMock.mock.calls.map(([input]) => String(input)).filter((url) => url.includes(path));
const detail = (name: string): Promise<HTMLElement> => screen.findByRole("complementary", { name });

describe("datasets", () => {
  test("a pressed dataset comes into view with the focus; a link from another page opens the page at its top", async () => {
    farBelow(["dataset"]);
    open("/runtime?view=data&dataset=market_panel", {});
    await detail("选中的数据集");
    expect(document.body).toHaveFocus();
    fireEvent.click(screen.getByRole("link", { name: "证券主表" }));
    await waitFor(async () => expect(await detail("选中的数据集")).toHaveFocus());
    expect(await detail("选中的数据集")).toHaveTextContent("证券主表过期");
  });

  test("the most overdue dataset comes first, with who refreshes it", async () => {
    open("/runtime", {});
    const inspector = await detail("选中的数据集");
    expect(inspector).toHaveTextContent("证券主表过期");
    expect(inspector).toHaveTextContent("刷新于2026-07-26已有 100 个交易日没有刷新");
    expect(inspector).toHaveTextContent("没有定时任务，由助手重建（scripts/u0_security_master.py），不用你处理");
    // Coverage reads tables; this dataset is dated by a JSON record.
    expect(within(inspector).queryByRole("button")).not.toBeInTheDocument();
  });

  test("the period and the number of stocks stand there at once; a table without days has nothing to look for gaps in", async () => {
    const extent = { rows: 15_654_904, symbolCount: 3_872, dateStart: "1999-11-10", dateEnd: "2026-12-24" };
    const fetchMock = open("/runtime?view=data&dataset=market_panel", { "/data/extent": extent, "/data/coverage": COVERAGE });
    const inspector = await detail("选中的数据集");
    await waitFor(() => expect(inspector).toHaveTextContent("日期1999-11-10 至 2026-12-24规模3,872 只股票，15,654,904 行检查覆盖和重复"));
    expect(calls(fetchMock, "/data/extent")[0]).toContain("path=runtime%2Fpanel.parquet&dateColumn=trade_date&symbolColumn=symbol");
    expect(calls(fetchMock, "/data/coverage")).toHaveLength(0);
    fireEvent.click(within(inspector).getByRole("button", { name: "检查覆盖和重复" }));
    await waitFor(() => expect(inspector).toHaveTextContent("重复没有"));
    expect(within(inspector).getAllByText("规模")).toHaveLength(1); // the full check stands in its place
    cleanup();

    open("/runtime?view=data&dataset=market_panel", { "/data/extent": { ...extent, dateStart: null, dateEnd: null } });
    await waitFor(async () => expect(await detail("选中的数据集")).toHaveTextContent("规模3,872 只股票"));
    expect(screen.queryByRole("button", { name: "检查覆盖和重复" })).toBeNull();
    cleanup();

    open("/runtime?view=data&dataset=market_panel", { "/data/extent": new Response(JSON.stringify({ detail: "这里存着盲测的打分和归档，揭盲前不能读。" }), { status: 422 }) });
    await waitFor(async () => expect(await detail("选中的数据集")).toHaveTextContent("日期和规模这里存着盲测的打分和归档，揭盲前不能读。"));
    expect(screen.queryByRole("button", { name: "检查覆盖和重复" })).toBeNull(); // it could only say the same
  });

  test("a coverage check runs only when asked and names each gap", async () => {
    const fetchMock = open("/runtime?view=data&dataset=market_panel", { "/data/coverage": COVERAGE });
    const inspector = await detail("选中的数据集");
    expect(inspector).toHaveTextContent("日行情面板");
    expect(calls(fetchMock, "/data/coverage")).toHaveLength(0);

    fireEvent.click(within(inspector).getByRole("button", { name: "检查覆盖和重复" }));

    await waitFor(() => expect(inspector).toHaveTextContent("整天缺失119 天这些日子整天都不在这个文件里，在 2000-05-08 到 2016-03-10 之间。每日打分只读 2025-03-14 起的行情，用不到它们。"));
    expect(within(inspector).getByText("119 天")).not.toHaveAttribute("data-tone");
    expect(inspector).toHaveTextContent("3,872 只股票，15,643,372 行这是 1999-11-10 以来出现过的全部股票；2026-12-21 有数据的是 3,632 只。");
    expect(calls(fetchMock, "/data/coverage")[0]).toContain("path=runtime%2Fpanel.parquet&dateColumn=trade_date&symbolColumn=symbol");
    expect(inspector).toHaveTextContent("重复没有");
    expect(inspector).toHaveTextContent("最后一天3,635 行");
    expect(inspector).not.toHaveTextContent("休市日");
  });

  test("a thin last day, closed days and an unknown calendar are not passed over", async () => {
    open("/runtime?dataset=market_panel", { "/data/coverage": {
      ...COVERAGE, lastDayRows: 4_691, typicalDayRows: 5_320, duplicateKeys: 7, unreadableRows: 2, missingSessions: null, closedDays: { count: 1, first: "2026-01-03", latest: ["2026-01-03"] }, calendarIssue: "交易日历不可读",
    } });
    const inspector = await detail("选中的数据集");
    fireEvent.click(within(inspector).getByRole("button", { name: "检查覆盖和重复" }));

    await waitFor(() => expect(inspector).toHaveTextContent("最后一天比平时少 12%"));
    expect(inspector).toHaveTextContent("重复7 行");
    expect(inspector).toHaveTextContent("整天缺失不知道交易日历不可读");
    expect(inspector).toHaveTextContent("休市日1 天有数据");
    expect(inspector).toHaveTextContent("读不出的行2 行");
  });

  test("missing days that end among those the scoring reads are a problem, however early they begin", async () => {
    open("/runtime?dataset=market_panel", { "/data/coverage": { ...COVERAGE, missingSessions: { count: 2, first: "2016-03-09", latest: ["2025-03-14", "2016-03-09"] } } });
    const inspector = await detail("选中的数据集");
    fireEvent.click(within(inspector).getByRole("button", { name: "检查覆盖和重复" }));
    expect((await within(inspector).findByText("2 天")).closest("[data-tone]")).toHaveAttribute("data-tone", "warning");
    expect(inspector).not.toHaveTextContent("用不到它们");
  });

  test.each([["2025-03-13", false], ["2025-03-14", true]])("a missing day the scoring reads is a problem, one before it is not: %s", async (day, problem) => {
    open("/runtime?dataset=market_panel", { "/data/coverage": { ...COVERAGE, lastDaySymbols: COVERAGE.symbolCount, missingSessions: { count: 1, first: day, latest: [day] } } });
    const inspector = await detail("选中的数据集");
    fireEvent.click(within(inspector).getByRole("button", { name: "检查覆盖和重复" }));
    const days = await within(inspector).findByText(problem ? "1 天" : /^1 天/);
    expect(days.closest("[data-tone]")?.getAttribute("data-tone") ?? null).toBe(problem ? "warning" : null);
    expect(inspector).toHaveTextContent(`这个文件里没有 ${day} 的任何一行。`);
    expect(inspector.textContent?.includes("每日打分只读")).toBe(!problem);
    expect(inspector).not.toHaveTextContent("出现过的全部股票"); // every stock has a row on the last day
  });

  test("the stocks behind the missing days have names; an answer that did not come is no empty list", async () => {
    const GAPS = { since: "2026-05-19", through: "2026-12-24", sourcePath: "runtime/panel.parquet", stocks: [
      { symbol: "600037.SH", name: "歌华有线", stopped: false, days: 48, first: "2026-05-19", last: "2026-07-24" }, { symbol: "600636.SH", name: null, stopped: true, days: 19, first: "2026-06-01", last: "2026-06-26" }] };
    open("/runtime?dataset=market_panel", { "/data/unexplained-gaps": GAPS });
    const rows = within(await screen.findByRole("list", { name: "缺日线的股票" })).getAllByRole("listitem");
    expect(rows.map((row) => row.textContent)).toEqual(["歌华有线 600037.SH缺 48 个交易日，2026-05-19 至 2026-07-24，之后又有行情", "600636.SH缺 19 个交易日，2026-06-01 至 2026-06-26，之后不再有行情"]);
    expect(within(rows[0]).getByRole("link")).toHaveAttribute("href", "/stock-replay?symbol=600037.SH");
    const block = document.getElementById("missing-stocks") as HTMLElement;
    expect(block).toHaveTextContent("是现在算出来的：对照日行情面板、交易日历和停牌、退市的记录，规则和每日健康检查相同，从 2026-05-19 数到 2026-12-24。");
    expect(screen.getByRole("link", { name: "看是哪几只股票、缺哪几天" })).toHaveAttribute("href", "/runtime?view=data&dataset=market_panel#missing-stocks");
    cleanup();

    open("/runtime?dataset=market_panel", { "/data/unexplained-gaps": new Response(JSON.stringify({ detail: "算不出是哪些股票：交易日历不可读" }), { status: 422 }) });
    await waitFor(() => expect(document.getElementById("missing-stocks")).toHaveTextContent("算不出是哪些股票：交易日历不可读"));
    expect(document.getElementById("missing-stocks")).not.toHaveTextContent("一只也没有");
    cleanup();

    open("/runtime?dataset=security_master", { "/data/unexplained-gaps": GAPS });
    await detail("选中的数据集");
    expect(document.getElementById("missing-stocks")).toBeNull();
  });

  test("an up-to-date dataset says what the healthcheck still holds against it, and where all of it stands", async () => {
    open("/runtime?view=data&dataset=market_panel", {});
    const inspector = await detail("选中的数据集");
    expect(inspector).toHaveTextContent("日行情面板最新1 项检查失败");
    expect(inspector).toHaveTextContent("健康检查里没有通过的行情完整性 从 2026-12-18 起有记录，共 3 个交易日6 只股票停止更新看是哪几只股票、缺哪几天你不用做什么：选股照常进行。");
    expect(within(inspector).getByRole("link", { name: "在今日总览看全部检查" })).toHaveAttribute("href", "/");
    const list = screen.getByRole("table", { name: "数据新鲜度" });
    expect(within(list).getByRole("row", { name: /日行情面板/ })).toHaveTextContent("最新1 项检查失败");
    expect(within(list).getByRole("row", { name: /证券主表/ })).not.toHaveTextContent("检查失败");
  });

  test("a refused check says why and can be tried again", async () => {
    let refused = true;
    open("/runtime?dataset=market_panel", { "/data/coverage": () => (refused ? new Response(JSON.stringify({ detail: "文件有 50,000,000 行，超过一次检查的上限。" }), { status: 422 }) : COVERAGE) });
    const inspector = await detail("选中的数据集");
    fireEvent.click(within(inspector).getByRole("button", { name: "检查覆盖和重复" }));
    expect(await within(inspector).findByText(/超过一次检查的上限/)).toBeInTheDocument();

    refused = false;
    fireEvent.click(within(inspector).getByRole("button", { name: "检查覆盖和重复" }));
    await waitFor(() => expect(inspector).toHaveTextContent("重复没有"));
  });
});

describe("files", () => {
  const FILES = index([file("metrics.json", { kind: "backtest" }), file("panel.parquet", { issues: [{ code: "content_hash_mismatch", message: "内容和清单里的校验码不一致" }], rows: 12, producer: "scripts/build.py", manifestPath: "runtime/data/x/manifest.json" })], { total: 230, hasNext: true, kinds: { dataset: 200, backtest: 30 } });
  const routes = { "/system/runtime-index": FILES, "/system/runtime-index/": TABLE };

  test("a link opens the file it names, not the first match", async () => {
    const fetchMock = open("/runtime?view=catalog&query=runtime%2Fdata%2Fx%2Fpanel.parquet", routes);
    const inspector = await detail("选中的文件");
    expect(inspector).toHaveTextContent("panel.parquet");
    expect(inspector).toHaveTextContent("内容和清单里的校验码不一致");
    expect(inspector).toHaveTextContent("行数12清单里的数字");
    expect(inspector).toHaveTextContent("来源scripts/build.py");
    expect(screen.getByRole("searchbox", { name: "查找" })).toHaveValue("runtime/data/x/panel.parquet");
    expect(calls(fetchMock, "/system/runtime-index?")[0]).toContain("query=runtime%2Fdata%2Fx%2Fpanel.parquet");
  });

  test("the content shows missing values as missing and offers the check only for a table with dates and codes", async () => {
    open("/runtime?query=runtime%2Fdata%2Fx%2Fpanel.parquet", routes);
    const content = await screen.findByRole("table", { name: "文件内容" });
    expect(within(content).getAllByRole("row")[1]).toHaveTextContent("000001.SZ2026-12-21空");
    expect(within(await detail("选中的文件")).getByRole("button", { name: "检查覆盖和重复" })).toBeInTheDocument();
    expect(keyColumns(["code", "date", "x"])).toEqual({ dateColumn: "date", symbolColumn: "code" });
    expect(keyColumns(["date", "nav"])).toBeNull();
  });

  test("a file without a preview says why, and one without a manifest admits it", async () => {
    open("/runtime?view=files", { "/system/runtime-index": index([file("weights.pt", { kind: "model" })]), "/system/runtime-index/": () => new Response(JSON.stringify({ status: "unavailable", data: null, issues: [{ code: "x", message: "这种格式没有预览。" }] })) });
    expect(await screen.findByText("这种格式没有预览。")).toBeInTheDocument();
    expect(await detail("选中的文件")).toHaveTextContent("没有清单，不知道由哪个程序生成");
  });

  test("a link to a file that was just written waits for the list to catch up", async () => {
    let answers = 0;
    const written = file("bars.parquet", { path: "runtime/data/imported/1/bars.parquet" });
    open("/runtime?query=runtime%2Fdata%2Fimported%2F1%2Fbars.parquet", {
      "/system/runtime-index": () => ((answers += 1) === 1 ? index([], { refreshing: true, kinds: {} }) : index([written])),
      "/system/runtime-index/": TABLE,
    });
    expect(await screen.findByText("还没有匹配的文件，列表正在更新，约几秒。")).toBeInTheDocument();
    expect(await screen.findByRole("complementary", { name: "选中的文件" })).toHaveTextContent("runtime/data/imported/1/bars.parquet");
    expect(screen.getByText(/列表更新于/)).toBeInTheDocument();
  });

  test("after an attempt to read the folder again that failed, the list says from when it is", async () => {
    open("/runtime?view=files", { "/system/runtime-index": index([file("weights.pt")], { refreshFailed: true }), "/system/runtime-index/": TABLE });
    expect(await screen.findByText("上一次更新失败，列表停在 2026-12-23 09:00（北京时间），可能缺最新的文件")).toBeInTheDocument();
    expect(screen.queryByText(/列表更新于/)).toBeNull();
  });

  test("a new search or kind starts at the first page and keeps the list while it loads", async () => {
    const fetchMock = open("/runtime?view=files", routes);
    fireEvent.click(await screen.findByRole("button", { name: "下一页" }));
    await waitFor(() => expect(calls(fetchMock, "/system/runtime-index?").at(-1)).toContain("page=2"));
    expect(screen.getByRole("table", { name: "文件" })).toBeInTheDocument();

    fireEvent.change(screen.getByRole("combobox", { name: "类型" }), { target: { value: "backtest" } });
    await waitFor(() => expect(calls(fetchMock, "/system/runtime-index?").at(-1)).toContain("kind=backtest&page=1"));
    expect(screen.getByRole("option", { name: "回测 30" })).toBeInTheDocument();
  });
});

describe("fetching", () => {
  test("a download needs codes and consent, and goes to a directory of its own", async () => {
    let sent: unknown;
    open("/runtime?view=fetch", { "/jobs/data": (_: URL, body: unknown) => { sent = body; return { ...JOB, type: "data" }; } });
    const start = await screen.findByRole("button", { name: "下载日行情" });
    expect(start).toBeDisabled();
    fireEvent.change(screen.getByRole("textbox", { name: "股票" }), { target: { value: "600519.SH" } });
    expect(screen.getByText("要联网。请先勾选允许联网。")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("checkbox", { name: /允许联网/ }));
    fireEvent.click(start);
    await waitFor(() => expect(sent).toMatchObject({ commandId: "fetch-tickflow-daily", parameters: { symbols: "600519.SH", output: expect.stringMatching(/^runtime\/data\/imported\/\d{8}-\d{6}-tickflow\/bars\.parquet$/) } }));
  });

  test("each source says how its prices are adjusted, and consent is asked again", async () => {
    open("/runtime?view=fetch", {});
    fireEvent.click(await screen.findByRole("checkbox", { name: /允许联网/ }));
    expect(screen.getByRole("complementary", { name: "启动" })).toHaveTextContent("价格和成交量都没有复权，成交量单位是手");
    fireEvent.change(screen.getByRole("combobox", { name: "做什么" }), { target: { value: "akshare" } });
    expect(screen.getByRole("checkbox", { name: /允许联网/ })).not.toBeChecked();
    expect(screen.getByRole("complementary", { name: "启动" })).toHaveTextContent("价格和成交量都没有复权，成交量单位是股");
  });

  test("quotes are not recorded while a field holds a number that does not count", async () => {
    let sent: unknown;
    open("/runtime?view=fetch", { "/jobs/data": (_: URL, body: unknown) => { sent = body; return { ...JOB, type: "data" }; }, "/connections": [{ id: "tickflow", connected: true }] });
    fireEvent.change(await screen.findByRole("combobox", { name: "做什么" }), { target: { value: "record" } });
    fireEvent.change(screen.getByRole("textbox", { name: "股票" }), { target: { value: "600519.SH" } });
    fireEvent.click(screen.getByRole("checkbox", { name: /允许联网/ }));
    const every = screen.getByRole("textbox", { name: "间隔（秒）" });
    fireEvent.change(every, { target: { value: "1" } });
    fireEvent.blur(every);
    const start = screen.getAllByRole("button").find((button) => button.dataset.variant === "primary") as HTMLElement;
    await waitFor(() => expect(start).toBeEnabled());
    fireEvent.click(start);
    expect(every).toHaveFocus();
    await act(async () => { await new Promise((done) => setTimeout(done, 20)); }); // a request would have left by now
    expect(sent).toBeUndefined();
  });

  test("an import offers the files waiting on the server", async () => {
    open("/runtime?view=fetch", { "/data/quarantine": [{ path: "runtime/import_quarantine/bars.csv", sizeBytes: 1_024, modifiedAt: "2026-12-22T00:00:00+00:00" }] });
    fireEvent.change(await screen.findByRole("combobox", { name: "做什么" }), { target: { value: "import" } });
    fireEvent.change(await screen.findByRole("option", { name: "bars.csv（1 KB）" }).then(() => screen.getByRole("combobox", { name: "文件" })), { target: { value: "runtime/import_quarantine/bars.csv" } });
    expect(screen.getByRole("button", { name: "导入服务器上的文件" })).toBeEnabled();
    expect(screen.queryByRole("checkbox", { name: /允许联网/ })).not.toBeInTheDocument();
  });

  test("finished jobs link to what they wrote, failed ones do not", async () => {
    const jobs: JobSummary[] = [
      { ...JOB, id: "ok", type: "data", commandId: "fetch-tickflow-daily", outputPaths: ["runtime/data/imported/1-tickflow/bars.parquet"] },
      { ...JOB, id: "bad", type: "data", commandId: "data-manager-transfer", status: "failed", outputPaths: ["runtime/data/imported/2-import/bars.parquet"] },
      { ...JOB, id: "other", commandId: "run-full-real-training-v7" },
    ];
    open("/runtime?view=fetch", { "/jobs": jobs });
    const history = await screen.findByRole("region", { name: "取数记录" });
    expect(within(history).getAllByRole("rowheader").map((cell) => cell.textContent)).toEqual(["下载日行情（TickFlow）", "导入或导出数据"]);
    expect(within(history).getAllByRole("link").map((link) => link.getAttribute("href"))).toEqual(["/runtime?query=runtime%2Fdata%2Fimported%2F1-tickflow%2Fbars.parquet"]);
  });
});

describe("sources", () => {
  const NOW = "2026-12-26T04:00:00Z";
  const show = async (path = "/runtime?view=sources", data: unknown = SOURCES, now = NOW): Promise<HTMLElement> => {
    vi.spyOn(Date, "now").mockReturnValue(Date.parse(now));
    open(path, { "/data/sources": data });
    return detail("选中的来源");
  };
  const picture = (): HTMLElement => screen.getByRole("region", { name: "每个来源覆盖的年份" });
  const line = (name: string): HTMLElement => within(picture()).getByRole("link", { name }).closest("li") as HTMLElement;
  const row = (name: string): HTMLElement => within(screen.getByRole("table", { name: "研究用的数据" })).getByRole("row", { name: new RegExp(`^${name}`) });
  const place = (element: Element | null, name: string): string => (element as HTMLElement).style.getPropertyValue(name);
  const NAMES = ["研究面板", "收盘快照", "之后的行情面板", "历史股本", "业绩预告", "公告标题", "新闻文字稿", "资金流"];

  test("one axis of years for all sources, each with its state and the count in words, and the two dates that bind research", async () => {
    await show();
    expect(picture()).toHaveTextContent("全部通过 1 个部分通过 4 个未通过 1 个没有测量 2 个绿色只说明我们做过的检查都通过了；来源本身的限制仍然在，点开一行就能看到。盲测从 2026-05-19 开始研究只用到 2025-08-29 的收益201020122014");
    expect(picture()).toHaveTextContent("灰色部分留给盲测，研究不能用那里的收益。两条线之间已经隔离，只能检查数据质量。 那几年没有通过 那几年没有比全");
    expect(within(picture()).getAllByRole("listitem").map((item) => item.querySelector("a")?.textContent)).toEqual(NAMES);
    expect(within(picture()).getAllByRole("heading", { level: 3 }).map(({ textContent }) => textContent)).toEqual(["行情", "公司", "新闻", "资金"]);

    const bar = line("研究面板").querySelector("i") as HTMLElement;
    // The axis runs from 2010 to the end of 2026, seventeen years: 2194 of its 6209 days lie before 2016-01-04.
    expect([place(bar.parentElement, "--from"), place(bar.parentElement, "--to")]).toEqual(["35.336%", "92.108%"]);
    const axis = picture().querySelector(".years");
    expect([place(axis, "--returns"), place(axis, "--blind")]).toEqual(["92.108%", "96.344%"]);
    expect(line("历史股本").querySelector("i")).toHaveAttribute("data-earlier"); // it began in 1984
    expect(bar).not.toHaveAttribute("data-earlier");
  });

  test("the tip has the period, the size, what became of every check, and every reason", async () => {
    await show();
    expect(line("研究面板")).toHaveTextContent("研究面板部分通过3 项里 1 项通过，1 项部分通过，1 项未通过2016-01-04 至 2025-08-2934 只股票，1,200 行3 项里 1 项通过，1 项部分通过，1 项未通过没有通过：“ST 有证据”有的检查没有比到每一行有的检查文件没有写明查的是哪一版");
    expect(line("收盘快照")).toHaveTextContent("2 项里 1 项部分通过，1 项没有做没有比全：4 天里的 2 天（2026-12-22、2026-12-25）没有做：“停牌和深交所的登记相同”");
    expect(line("之后的行情面板")).toHaveTextContent("2 项里 1 项通过，1 项未通过没有通过：105 天里的 7 天；没有比全：105 天里的 81 天（2026-07-24 至 2026-11-23）没有通过：“昨收相同”"); // too many stretches to name them
    expect(line("新闻文字稿")).toHaveTextContent("2 项里 2 项部分通过没有通过：2016、2021 年；没有比全：2017–2020 年");
    expect(line("历史股本")).toHaveTextContent(/全部通过1 项里 1 项通过.*1 项里 1 项通过$/);
    expect(line("公告标题")).toHaveTextContent("公告标题没有测量1 项里 0 项通过，1 项没有做起止日期没有记录未记录未记录1 项里 0 项通过，1 项没有做检查时用的是另一版文件，对现在这一版什么也没说");
    expect(line("资金流")).toHaveTextContent(/没有检查过有文件不在原来的位置$/);
  });

  test("only what passed every check is green and ticked, in the picture, in the table, and in the details", async () => {
    await show();
    const TONES = { 研究面板: "warning", 收盘快照: "warning", 之后的行情面板: "warning", 历史股本: "success", 业绩预告: "danger", 公告标题: "neutral", 新闻文字稿: "warning", 资金流: "neutral" };
    const sign = (inside: Element | null): string => inside?.querySelector("svg")?.innerHTML ?? "";
    const tick = sign(line("历史股本").querySelector(".ops-state"));
    for (const [name, tone] of Object.entries(TONES)) {
      expect([name, line(name).querySelector(".ops-state")?.getAttribute("data-tone"), row(name).querySelector(".atlas-chip")?.getAttribute("data-tone")]).toEqual([name, tone, tone]);
      expect([name, sign(line(name).querySelector(".ops-state")) === tick]).toEqual([name, tone === "success"]);
      expect(line(name).querySelector(".years-track > i:not([data-missed])")?.getAttribute("data-tone") ?? tone).toBe(tone);
    }
    cleanup();
    for (const [id, tones] of Object.entries({ panel: ["danger", "warning", "success"], "closing-snapshots": ["neutral", "warning"], news: ["warning", "warning"], notices: ["neutral"], previews: ["danger", "success"] })) {
      const inspector = await show(`/runtime?view=sources&source=${id}`);
      const marks = [...within(inspector).getByRole("list", { name: "检查结果" }).querySelectorAll(".ops-state")];
      expect([id, marks.map((mark) => mark.getAttribute("data-tone"))]).toEqual([id, tones]);
      expect([id, marks.map((mark) => sign(mark) === tick)]).toEqual([id, tones.map((tone) => tone === "success")]);
      expect([id, inspector.querySelector(".atlas-chip")?.getAttribute("data-tone") === "success"]).toEqual([id, false]);
      cleanup();
    }
  });

  test("the years with a failed check or without a comparison are marked on the bar", async () => {
    await show();
    const marks = [...line("新闻文字稿").querySelectorAll<HTMLElement>("[data-missed]")];
    // 2016 begins with the source, on 25 February, and a failed year is drawn over one that was not compared.
    expect(marks.map((mark) => [mark.dataset.missed, place(mark, "--from"), place(mark, "--to")])).toEqual([["unmeasured", "41.182%", "64.696%"], ["failed", "36.173%", "41.166%"], ["failed", "64.713%", "70.575%"]]);
    expect(line("研究面板").querySelector("[data-missed]")).toBeNull();
    expect([...picture().querySelectorAll(".years-note [data-missed]")].map((mark) => mark.getAttribute("data-missed"))).toEqual(["failed", "unmeasured"]);
  });

  test("the table keeps the order of the subjects and says the same as text; what is not known is not a zero", async () => {
    await show();
    const table = screen.getByRole("table", { name: "研究用的数据" });
    expect(within(table).getAllByRole("row").slice(1).map((item) => within(item).getByRole("link").textContent)).toEqual(NAMES);
    expect(row("研究面板").textContent?.replaceAll("\u00a0", " ")).toBe("研究面板 r332016-01-04 至 2025-08-2934 只股票，1,200 行部分通过 3 项里 1 项通过，1 项部分通过，1 项未通过没有通过：“ST 有证据”");
    expect(row("公告标题")).toHaveTextContent("公告标题未记录未记录没有测量 1 项里 0 项通过，1 项没有做检查时用的是另一版文件");
    // Both kinds of years, and a check that failed or was not made as a whole is in the count.
    expect(row("新闻文字稿")).toHaveTextContent("1,200 行部分通过 2 项里 2 项部分通过没有通过：2016、2021；没有比全：2017–2020");
    expect(row("收盘快照")).toHaveTextContent("部分通过 2 项里 1 项部分通过，1 项没有做没有比全：4 天里的 2 天");
    expect(row("历史股本")).toHaveTextContent(/全部通过 1 项里 1 项通过$/);
    expect(row("资金流")).toHaveTextContent("没有测量 没有检查过有文件不在原来的位置");
    // The newest closing prices are ahead of the table of daily prices, and no other row says so.
    expect(within(table).getAllByText(/日线主表/).map(({ textContent }) => textContent)).toEqual(["比日线主表新；主表还没更新"]);
  });

  test("the chosen source: what did not pass first, each check in words, its limits, questions and files", async () => {
    const inspector = await show();
    expect(within(inspector).getByRole("heading", { level: 2 })).toHaveTextContent("研究面板 r33");
    expect(inspector).toHaveTextContent("3 项里 1 项通过，1 项部分通过，1 项未通过回到上面的图研究面板里有什么。一行是一只股票的一个交易日日期2016-01-04 至 2025-08-29规模34 只股票，1,200 行来源交易所只供个人研究，不得再分发更新已经完成，不再改动检查结果");
    expect(within(inspector).getByRole("list", { name: "检查结果" })).toHaveTextContent("ST 有证据未通过 · 7 行不知道为什么整个来源不算没通过：这些行不买入。和第二来源相同部分通过 · 比了 1,100 行 · 只比了 99.6% 的行 · 检查文件没有写明查的是哪一版没有重复通过 · 重复 0 行");
    expect(inspector).toHaveTextContent("结果读自 runtime/data/panel.checks.json、runtime/data/panel.json");
    expect(inspector).toHaveTextContent("限制有一处不全。");
    expect(await within(inspector).findByRole("link", { name: "每周选 50 只能不能跑赢等权？" })).toHaveAttribute("href", "/runs#E1");
    expect(within(inspector).getByRole("link", { name: "GONE" })).toHaveAttribute("href", "/runs#GONE"); // a question the register does not know keeps its id
    const [train, panel] = within(inspector).getAllByRole("group");
    expect([train, panel].map((files) => files.querySelector("summary")?.textContent)).toEqual(["训练用的表900 行2016-01-04 至 2025-08-29", "评估用的面板1,200 行2016-01-04 至 2025-08-29"]);
    // Only the fingerprint of a file can be computed on the shell; the other one must not look as if it could.
    expect(train).toHaveTextContent("内容指纹ccc333它由表里的内容算出，不是文件的 SHA-256，不能用 sha256sum 核对。");
    expect(panel).toHaveTextContent("路径runtime/data/panel.parquet生成时间2026-12-26 02:50（北京时间）数字读自runtime/data/panel.jsonSHA-256sha256sum /srv/quant/runtime/data/panel.parquet复制输出必须以这一串开头：aaa111");
  });

  test("a check that was never made says why, and a comparison of nearly every row does not say 100 %", async () => {
    const only = (...checks: Array<Partial<SourceCheck>>): DataSources => ({ ...SOURCES, sources: [{ ...SOURCES.sources![0], result: "limited", checks: checks.map((change) => ({ ...SOURCES.sources![0].checks[0], figure: null, ...change })) }] });
    const never = await show(undefined, only({ label: "公布之后才可用", state: "unmeasured", unmade: "从来没有数过有多少行不符" }));
    expect(within(never).getByRole("list", { name: "检查结果" }).textContent).toBe("公布之后才可用没有测量 · 从来没有数过有多少行不符");
    cleanup();
    const nearly = await show(undefined, only({ label: "甲", state: "limited", inPart: true, reached: 0.99971 }, { label: "乙", state: "limited", inPart: true }, { label: "丙", state: "failed", inPart: true, reached: 0.927 }));
    expect(within(nearly).getByRole("list", { name: "检查结果" }).textContent).toBe("丙未通过 · 只比了 92.7% 的行甲部分通过 · 只比了 99.9% 的行乙部分通过 · 没有比到每一行");
  });

  test("the days of a check are named, or counted where they are many; a line never breaks inside one", async () => {
    const inspector = await show("/runtime?view=sources&source=closing-snapshots");
    const checks = within(inspector).getByRole("list", { name: "检查结果" });
    expect(checks).toHaveTextContent("停牌和深交所的登记相同没有测量 · 没有比全：4 天里的 4 天（2026-12-22 至 2026-12-25）价格相同部分通过 · 没有比全：4 天里的 2 天（2026-12-22、2026-12-25）");
    expect([...checks.querySelectorAll("time")].map(({ textContent }) => textContent)).toEqual(["2026-12-22", "2026-12-25", "2026-12-22", "2026-12-25"]);
    expect(inspector).toHaveTextContent("来源交易所使用条件没有记录：不要转给别人");
    expect(inspector).toHaveTextContent("日子和命令在上面的“要你做的”里比日线主表新：主表到 2026-12-21，原定 2026-12-23（周三）更新，还没有");
  });

  test("checks of another version, a missing file and an unreadable manifest are said", async () => {
    const inspector = await show("/runtime?view=sources&source=notices");
    expect(inspector).toHaveTextContent("公告标题没有测量");
    expect(inspector).toHaveTextContent("检查时用的是另一版文件，对现在这一版什么也没说，所以算作没有测量。");
    expect(inspector).toHaveTextContent("日期未记录规模未记录");
    expect(inspector).toHaveTextContent("登记过的研究问题都还没有用到它。");
    cleanup();

    const lost = await show("/runtime?view=sources&source=flows");
    expect(lost).toHaveTextContent("有文件不在原来的位置，所以算作没有测量。没有检查过。");
    expect(within(lost).getAllByRole("group")[0]).toHaveTextContent("路径runtime/data/margin.parquet没有找到生成时间未记录数字读自runtime/data/margin.jsonSHA-256未记录");
    cleanup();

    const [first] = SOURCES.sources!;
    const damaged = { ...first, id: "damaged", result: "unmeasured", problem: "unreadable", tables: [{ ...first.tables[1], readable: false }] };
    const unread = await show("/runtime?view=sources", { ...SOURCES, sources: [damaged] });
    expect(unread).toHaveTextContent("有一份清单读不出来，所以算作没有测量。");
    expect(unread).toHaveTextContent("数字读自runtime/data/panel.json读不出来");
  });

  test("what the owner does by hand stands first: when it is due, when it was last done, and commands to copy", async () => {
    const copied = vi.fn(async () => undefined);
    vi.stubGlobal("navigator", Object.assign(Object.create(navigator), { clipboard: { writeText: copied } }));
    await show();
    const box = screen.getByRole("region", { name: "要你做的" });
    expect(box.compareDocumentPosition(picture()) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const [panel, snapshots, ...others] = within(box).getAllByRole("group");
    expect(others).toEqual([]);
    // Due on the 26th, which is today in Beijing: it stands first and open.
    expect(panel.querySelector("summary")).toHaveTextContent("之后的行情面板今天要做上一次 2026-12-26每月一次 最迟 2026-12-29（周二）开盘前");
    expect(snapshots.querySelector("summary")?.textContent).toBe("收盘快照下一次 2026-12-28（周一）上一次 2026-12-25每个交易日，北京时间 16:20 到 24 点");
    expect([panel, snapshots].map((group) => (group as HTMLDetailsElement).open)).toEqual([true, false]);
    expect(panel).toHaveTextContent("两步依次做。现在的数据到 2026-12-25。取日线。cd /srv/quant && python3 scripts/panel.py fetch复制接成一张表。cd /srv/quant && python3 scripts/panel.py assemble复制");
    fireEvent.click(within(panel).getAllByRole("button", { name: "复制" })[1]);
    await waitFor(() => expect(within(panel).getAllByRole("status")[1]).toHaveTextContent("已复制"));
    expect(copied).toHaveBeenCalledWith("cd /srv/quant && python3 scripts/panel.py assemble");
    expect(within(panel).getAllByRole("status")[0]).toBeEmptyDOMElement();
    cleanup();
    // Before anything is due, the next one still shows its command.
    await show(undefined, undefined, "2026-12-24T04:00:00Z");
    expect(within(screen.getByRole("region", { name: "要你做的" })).getAllByRole("group").map((group) => (group as HTMLDetailsElement).open)).toEqual([true, false]);
  });

  test("work that is late says since when, a day that nobody can compute is not made up, and without work by hand there is no box", async () => {
    const sources = SOURCES.sources!;
    await show("/runtime?view=sources", { ...SOURCES, sources: sources.map((source) => (source.byHand ? { ...source, byHand: { ...source.byHand, next: "2026-12-25", until: null } } : source)) });
    expect(screen.getByRole("region", { name: "要你做的" })).toHaveTextContent("收盘快照原定 2026-12-25，还没做上一次 2026-12-25");
    cleanup();
    await show("/runtime?view=sources", { ...SOURCES, sources: sources.map((source) => (source.byHand ? { ...source, byHand: { ...source.byHand, next: null, until: null, done: null, through: null } } : source)) });
    expect(screen.getByRole("region", { name: "要你做的" })).toHaveTextContent("收盘快照读不到交易日历，算不出下一次还没有做过");
    cleanup();
    await show("/runtime?view=sources", { ...SOURCES, sources: sources.map((source) => ({ ...source, byHand: null })) });
    expect(screen.queryByRole("region", { name: "要你做的" })).toBeNull();
  });

  test("a missed closing snapshot is named in the box until the next one is saved, and with the source for good", async () => {
    const missed = (lost: string[], through: string): DataSources => ({ ...SOURCES, sources: SOURCES.sources!.map((source) => (source.id === "closing-snapshots" ? { ...source, lost, byHand: { ...source.byHand!, through, done: through, next: "2026-12-30" } } : source)) });
    const box = async (lost: string[], through: string): Promise<[string | null | undefined, HTMLElement]> => {
      const inspector = await show("/runtime?view=sources&source=closing-snapshots", missed(lost, through), "2026-12-30T04:00:00Z");
      const row = within(screen.getByRole("region", { name: "要你做的" })).getAllByRole("group").find((group) => group.textContent?.startsWith("收盘快照"));
      return [row?.querySelector("summary")?.textContent, inspector];
    };
    const [said, inspector] = await box(["2026-12-23", "2026-12-28", "2026-12-29"], "2026-12-25");
    // The panel was due four days earlier, but it can wait: today's snapshot is gone tomorrow. Both are due, so both stand open.
    const due = within(screen.getByRole("region", { name: "要你做的" })).getAllByRole("group") as HTMLDetailsElement[];
    expect(due.map((group) => [group.querySelector("strong")?.textContent, group.querySelector("em")?.textContent, group.open])).toEqual([["收盘快照", "今天要做", true], ["之后的行情面板", "原定 2026-12-26，还没做", true]]);
    expect(said).toBe("收盘快照今天要做上一次 2026-12-25每个交易日，北京时间 16:20 到 24 点漏了 2 天，补不回来：2026-12-28、2026-12-29");
    expect(inspector).toHaveTextContent("日期2026-12-22 至 2026-12-25漏了 3 天，补不回来：2026-12-23、2026-12-28、2026-12-29规模");
    cleanup();
    const [after, facts] = await box(["2026-12-23", "2026-12-24", "2026-12-25", "2026-12-28"], "2026-12-29");
    expect(after).toBe("收盘快照今天要做上一次 2026-12-29每个交易日，北京时间 16:20 到 24 点");
    expect(facts).toHaveTextContent("漏了 4 天，补不回来：2026-12-23 至 2026-12-28");
  });

  test("a pressed source is in the address and comes into view, from the picture and from the table, and a button leads back", async () => {
    farBelow(["source"]);
    await show();
    fireEvent.click(within(picture()).getByRole("link", { name: "新闻文字稿" }));
    await waitFor(async () => expect(await detail("选中的来源")).toHaveFocus());
    expect(await detail("选中的来源")).toHaveTextContent("新闻文字稿部分通过");
    expect(within(row("新闻文字稿")).getByRole("link")).toHaveAttribute("aria-current", "true");
    fireEvent.click(within(await detail("选中的来源")).getByRole("button", { name: "回到上面的图" }));
    expect(within(line("新闻文字稿")).getByRole("link")).toHaveFocus();
    expect(within(line("新闻文字稿")).getByRole("link")).not.toHaveAttribute("tabindex"); // it stays where Tab finds it
    fireEvent.click(within(row("历史股本")).getByRole("link"));
    await waitFor(async () => expect(await detail("选中的来源")).toHaveTextContent("历史股本全部通过1 项里 1 项通过"));
    expect(line("历史股本")).toHaveAttribute("data-selected");
  });

  test("without the last day of returns no line is drawn; without the list there is an error, not an empty page", async () => {
    await show("/runtime?view=sources", { ...SOURCES, returnsUntil: null });
    expect(picture()).toHaveTextContent("读不到研究只用到哪天的收益");
    expect(place(picture().querySelector(".years"), "--returns")).toBe("");
    expect(picture()).toHaveTextContent("盲测从 2026-05-19 开始");
    expect(picture()).not.toHaveTextContent("两条线之间");
    cleanup();
    open("/runtime?view=sources", { "/data/sources": { ...SOURCES, sources: null } });
    expect(await screen.findByText("读不到研究数据的来源")).toBeInTheDocument();
    expect(screen.getByText("configs/data_sources.json")).toBeInTheDocument();
  });
});

describe("cleanup", () => {
  test("nothing is preselected, and deleting needs the typed word", async () => {
    let sent: unknown;
    open("/runtime?view=cleanup", { "/system/runtime-cleanup": (_: URL, body: unknown) => (body ? ((sent = body), { deletedFiles: 631, freedBytes: 875_725, errors: [], auditPath: "runtime/reports/quant_ui/cleanup/c.json" }) : CLEANUP) });
    expect(await detail("磁盘")).toHaveTextContent("已用 84%");
    expect(screen.getAllByRole("checkbox").filter((box) => (box as HTMLInputElement).checked)).toHaveLength(0);
    expect(screen.queryByRole("button", { name: /^删除/ })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("checkbox", { name: /测试程序登记的模型/ }));
    const remove = screen.getByRole("button", { name: "删除 631 个文件" });
    fireEvent.change(screen.getByRole("textbox", { name: "输入 DELETE 确认" }), { target: { value: "delete" } });
    expect(remove).toBeDisabled();
    fireEvent.change(screen.getByRole("textbox", { name: "输入 DELETE 确认" }), { target: { value: "DELETE" } });
    fireEvent.click(remove);

    expect(await screen.findByText(/已删除 631 个文件/)).toHaveTextContent("记录在 runtime/reports/quant_ui/cleanup/c.json");
    expect(sent).toEqual({ candidateIds: ["a"], confirmation: "DELETE" });
  });

  test("files that could not be deleted are named", async () => {
    open("/runtime?view=cleanup", { "/system/runtime-cleanup": (_: URL, body: unknown) => (body ? { deletedFiles: 1, freedBytes: 0, errors: [{ path: "runtime/x.json", message: "Permission denied" }], auditPath: "runtime/c.json" } : CLEANUP) });
    fireEvent.click(await screen.findByRole("checkbox", { name: /旧的训练数据集/ }));
    fireEvent.change(screen.getByRole("textbox", { name: "输入 DELETE 确认" }), { target: { value: "DELETE" } });
    fireEvent.click(screen.getByRole("button", { name: "删除 2 个文件" }));
    expect(await screen.findByText(/1 个没有删掉：runtime\/x.json，Permission denied。/)).toBeInTheDocument();
  });
});
