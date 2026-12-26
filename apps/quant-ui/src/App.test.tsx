import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { App } from "./App";
import { farBelow } from "./test/farBelow";
import { operationsHealth } from "./test/operationsHealth";
import { paperAccount } from "./test/paperAccount";
import { JOB, RESULT, RUN } from "./test/run";

vi.mock("./components/EChart", () => ({
  EChart: () => <div data-testid="chart" />,
}));

afterEach(() => {
  cleanup();
  Reflect.deleteProperty(Element.prototype, "scrollIntoView");
  vi.unstubAllGlobals();
  window.localStorage.clear();
  window.history.replaceState({}, "", "/");
});

function installFetchMock(found: unknown[] = [], served: Record<string, unknown> = {}): void {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const known = Object.keys(served).find((path) => url.split("?")[0].endsWith(path));
    const data = known ? served[known] : url.includes("/operations/health") ? operationsHealth() : url.includes("/paper/account") ? paperAccount() : url.includes("/api/search") ? { query: "", groups: found } : url.includes("/jobs") ? [] : undefined;
    // An answer in the wrong shape breaks a page a moment after its heading is there. What a test does not serve stays unanswered.
    if (data === undefined) return new Promise<Response>(() => undefined);
    return new Response(JSON.stringify({
      status: Array.isArray(data) && data.length === 0 ? "empty" : "ready",
      data,
      issues: [],
    }), { status: 200, headers: { "Content-Type": "application/json" } });
  }));
}

function renderApp(path = "/"): void {
  window.history.replaceState({}, "", path);
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[path]}>
        <App />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

test("the shell shows the pipeline state on every page", async () => {
  installFetchMock();
  renderApp("/help");

  expect(await screen.findByLabelText("QuantAgent 模块栏")).toBeInTheDocument();
  expect(await screen.findByRole("button", { name: /流水线失败 · 已 91 个交易日/ })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "实盘已禁用" })).toBeInTheDocument(); // by name, also where a phone shows its sign only
  // The newer of the two sources of closing prices, and in the tip both: the pages show the 22nd, the factors know the 21st.
  const prices = screen.getByRole("button", { name: "行情截至 2026-12-22" });
  expect(prices.title).toBe("收盘快照 2026-12-22：首页、个股图表、纸面账户估值\n日线主表 2026-12-21：因子和盲测打分；原定 2026-12-23（周三）更新，还没有");
  fireEvent.click(screen.getByRole("button", { name: /告警/ }));
  expect(await screen.findByText("每日流水线：失败")).toBeInTheDocument();
});

test("the browser tab says which page it is, and nothing moves the place where the first Tab starts", async () => {
  const scrollIntoView = vi.fn(); // it scrolls the page as well, and makes Tab start at what it showed
  Element.prototype.scrollIntoView = scrollIntoView; // jsdom has none
  installFetchMock();
  renderApp("/backtests");

  expect(await screen.findByRole("heading", { level: 1, name: "回测" })).toBeInTheDocument();
  expect(document.title).toBe("回测 · QuantAgent");
  fireEvent.click(screen.getByRole("button", { name: "打开帮助中心" }));
  await waitFor(() => expect(document.title).toBe("帮助中心 · QuantAgent"));
  expect(scrollIntoView).not.toHaveBeenCalled();
});

test("a dead API leaves the pipeline, live-trading and kill-switch chips unknown", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { status: 503 })));
  renderApp("/help");

  expect(await screen.findByRole("button", { name: /流水线状态未知/ })).toBeInTheDocument();
  expect(await screen.findByRole("button", { name: /纸面熔断：未知/ })).toBeInTheDocument();
  expect(screen.getByText("实盘状态未知")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "行情截至 未知" })).not.toHaveAttribute("title");
});

test("a link to a removed page opens the page that took over", async () => {
  installFetchMock();
  renderApp("/training?job=job_1");

  expect(await screen.findByRole("heading", { name: "模型" })).toBeInTheDocument();
});

test("a recent job opens its run at the run itself, not two screens above it", async () => {
  farBelow(["chosen"]);
  installFetchMock([], { "/jobs": [{ ...JOB, runId: RUN.runId }], "/strategies/runs": [RUN], [`/runs/${RUN.runId}`]: { ...RUN, result: RESULT } });
  renderApp("/");
  const pane = await screen.findByRole("region", { name: "今日总览 主工作区" });
  pane.style.overflowY = "auto";
  fireEvent.click(await within(await screen.findByRole("region", { name: "最近的任务" })).findByRole("link", { name: /策略全流程/ }));
  await waitFor(() => expect(screen.getByRole("group", { name: "选中的结果" })).toHaveFocus());
  expect(pane.scrollTop).toBe(1_992);
  vi.restoreAllMocks();
});

test("an unknown address says so in its own tab and leaves the landing page alone", async () => {
  installFetchMock();
  const home = { id: "home", moduleId: "dashboard", path: "/", title: "今日总览", pinned: true, createdAt: 1 };
  window.localStorage.setItem("quantagent.workstation.vnext.v2", JSON.stringify({ version: 3, tabs: [home], activeTabId: "home" }));
  renderApp("/no-such-page");

  expect(await screen.findByRole("heading", { level: 1, name: "没有这个页面" })).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "关闭 没有这个页面" })).toBeInTheDocument();
  fireEvent.click(screen.getByTitle("/"));
  expect(await screen.findByRole("heading", { level: 1, name: "今日总览" })).toBeInTheDocument();
});

test("a retired legacy query still opens the workstation", async () => {
  installFetchMock();
  renderApp("/?ui=legacy");

  expect(await screen.findByRole("heading", { name: "今日总览" })).toBeInTheDocument();
});

test("opens QuantAgent help internally from the VNext command bar", async () => {
  installFetchMock();
  renderApp("/");

  fireEvent.click(await screen.findByRole("button", { name: "打开帮助中心" }));
  expect(await screen.findByRole("heading", { name: "帮助中心" })).toBeInTheDocument();
  expect(document.querySelector('a[href^="http"]')).toBeNull();
});

test("theme and density are chosen in one menu and kept together", async () => {
  installFetchMock();
  renderApp("/");

  const shell = (): Element | null => document.querySelector(".vnext-shell");
  fireEvent.click(await screen.findByRole("button", { name: "显示设置" }));
  expect(shell()).toHaveClass("theme-night", "density-comfortable");
  expect(within(screen.getByRole("group", { name: "密度" })).getByRole("menuitemradio", { name: /舒适/ })).toBeChecked();
  fireEvent.click(screen.getByRole("menuitemradio", { name: /日间/ }));
  fireEvent.click(screen.getByRole("menuitemradio", { name: /紧凑/ }));

  expect(shell()).toHaveClass("theme-day", "density-compact");
  await waitFor(() => expect(JSON.parse(window.localStorage.getItem("quantagent.workstation.vnext.v2") ?? "{}")).toMatchObject({ theme: "day", density: "compact" }));
});

test("the module rail opens at any width and stays icons on a phone", async () => {
  installFetchMock();
  renderApp("/help");

  const rail = await screen.findByLabelText("QuantAgent 模块栏");
  // 1024 px is a small laptop: icons first, labels on request.
  expect(within(rail).queryByText("回测")).not.toBeInTheDocument();
  fireEvent.click(within(rail).getByRole("button", { name: "展开模块栏" }));
  expect(within(rail).getByText("回测")).toBeInTheDocument();
  expect(document.querySelector(".vnext-shell")).not.toHaveClass("rail-collapsed");

  vi.stubGlobal("matchMedia", (query: string) => ({ matches: query === "(max-width: 760px)" }));
  fireEvent(window, new Event("resize"));
  expect(within(rail).queryByText("回测")).not.toBeInTheDocument();
  expect(document.querySelector(".vnext-shell")).toHaveClass("rail-collapsed");
});

test("a page has one tab, which keeps its last address; what an older version saved is reduced to that", async () => {
  installFetchMock([{ type: "artifact", label: "产物", items: [{ id: "a1", label: "600519.csv", detail: "", path: "/runtime?query=600519.csv" }] }]);
  const tabs = (): string[] => screen.getAllByRole("button", { name: /^管理 .* 标签$/ }).map((button) => button.getAttribute("aria-label")?.split(" ")[1] ?? "");
  renderApp("/runtime?view=cleanup");
  const rail = await screen.findByLabelText("QuantAgent 模块栏");
  fireEvent.click(within(rail).getByTitle(/^回测 · /));
  fireEvent.click(await screen.findByRole("button", { name: /^搜索股票/ }));
  const input = screen.getByRole("combobox", { name: /^搜索股票/ });
  fireEvent.change(input, { target: { value: "600519.csv" } });
  fireEvent.click(await screen.findByRole("option", { name: /600519\.csv/ }));
  expect(await screen.findByTitle("/runtime?query=600519.csv")).toBeInTheDocument();
  expect(tabs()).toEqual(["数据与产物", "回测"]);
  cleanup();

  const tab = (id: string, path: string, more = {}): object => ({ id, path, moduleId: "x", title: "x", pinned: false, createdAt: 1, ...more });
  window.localStorage.setItem("quantagent.workstation.vnext.v2", JSON.stringify({ version: 3, activeTabId: "b", tabs: [
    tab("home", "/", { pinned: true }), tab("a", "/runs?run=1"), tab("b", "/runs?run=2"), tab("c", "/runs?run=3"), tab("d", "/backtests?run=1"), tab("e", "/backtests?run=2"),
    tab("f", "/backtests?workspaceInstance=1")] }));
  renderApp("/runs?run=2");
  await screen.findByTitle("/runs?run=2");
  expect(tabs()).toEqual(["今日总览", "研究运行", "回测", "回测"]);
  expect(screen.getByTitle("/backtests?run=2")).toBeInTheDocument();
  expect(screen.getByTitle("/backtests?workspaceInstance=1")).toBeInTheDocument(); // a copy was asked for
});

test("a pinned tab keeps its address, and the side bar returns to a page as it was left", async () => {
  // A stock pinned to be kept showed the next one that was opened, and one press in the side bar forgot what was chosen on a page.
  installFetchMock([{ type: "artifact", label: "产物", items: [{ id: "a1", label: "电子", detail: "", path: "/?industry=x" }] }]);
  const tab = (id: string, path: string, pinned = false): object => ({ id, path, moduleId: "x", title: "x", pinned, createdAt: 1 });
  window.localStorage.setItem("quantagent.workstation.vnext.v2", JSON.stringify({ version: 3, activeTabId: "home", tabs: [
    tab("home", "/", true), tab("kept", "/stock-replay?symbol=600519.SH", true), tab("left", "/factors?factor=alpha042")] }));
  renderApp("/");
  const open = (): string[] => [...document.querySelectorAll<HTMLElement>(".vnext-tab-main")].map((button) => button.title);
  const find = async (text: string): Promise<void> => {
    fireEvent.click(await screen.findByRole("button", { name: /^搜索股票/ }));
    fireEvent.change(screen.getByRole("combobox", { name: /^搜索股票/ }), { target: { value: text } });
  };
  await find("920819");
  fireEvent.keyDown(screen.getByRole("combobox", { name: /^搜索股票/ }), { key: "Enter" });
  const four = ["/", "/stock-replay?symbol=600519.SH", "/factors?factor=alpha042", "/stock-replay?symbol=920819.BJ"];
  await waitFor(() => expect(open()).toEqual(four));
  fireEvent.click(screen.getByTitle(four[1])); // read the pinned one, and open another from there: its own tab takes it
  await find("920002");
  fireEvent.keyDown(screen.getByRole("combobox", { name: /^搜索股票/ }), { key: "Enter" });
  await waitFor(() => expect(open()).toEqual([...four.slice(0, 3), "/stock-replay?symbol=920002.BJ"]));

  fireEvent.click(within(await screen.findByLabelText("QuantAgent 模块栏")).getByTitle(/^因子实验室 · /));
  await waitFor(() => expect(document.title).toBe("因子实验室 · QuantAgent"));
  expect(open()).toContain(four[2]);

  await find("电子"); // the start page is pinned from the beginning and has one tab all the same
  fireEvent.click(await screen.findByRole("option", { name: /电子/ }));
  await waitFor(() => expect(open()).toEqual(["/?industry=x", four[1], four[2], "/stock-replay?symbol=920002.BJ"]));
  const before = open();
  fireEvent.click(screen.getByTitle(four[1]));
  await waitFor(() => expect(document.title).toBe("个股图表 · QuantAgent"));
  cleanup();
  renderApp(four[1]);
  await waitFor(() => expect(open()).toEqual(before)); // and all of it is there after a reload
});

test("the side bar opens a page beside the one in the second pane, which stays as it is", async () => {
  installFetchMock();
  const tab = (id: string, path: string, pinned = false): object => ({ id, path, moduleId: "x", title: "x", pinned, createdAt: 1 });
  window.localStorage.setItem("quantagent.workstation.vnext.v2", JSON.stringify({ version: 3, activeTabId: "home", split: { tabId: "right", direction: "right" },
    tabs: [tab("home", "/", true), tab("right", "/backtests?run=1")] }));
  renderApp("/");
  fireEvent.click(within(await screen.findByLabelText("QuantAgent 模块栏")).getByTitle(/^回测 · /));
  expect(await screen.findByRole("region", { name: "回测 主工作区" })).toBeInTheDocument();
  expect([...document.querySelectorAll<HTMLElement>(".vnext-tab-main")].map((button) => button.title)).toEqual(["/", "/backtests?run=1", "/backtests"]);
  expect(within(screen.getByRole("region", { name: "回测 分屏工作区" })).getByText("/backtests?run=1")).toBeInTheDocument();
});

test("supports duplicate workspace instances and a real split pane", async () => {
  installFetchMock();
  renderApp("/");

  const rail = await screen.findByLabelText("QuantAgent 模块栏");
  fireEvent.click(within(rail).getByTitle("回测 · 结论 净值 委托"));
  expect(await screen.findByRole("heading", { name: "回测" })).toBeInTheDocument();

  fireEvent.click(screen.getByRole("button", { name: "管理 回测 标签" }));
  fireEvent.click(screen.getByRole("menuitem", { name: /复制实例/ }));
  await waitFor(() => expect(screen.getAllByRole("button", { name: "管理 回测 标签" })).toHaveLength(2));

  fireEvent.click(screen.getAllByRole("button", { name: "管理 回测 标签" })[0]);
  fireEvent.click(screen.getByRole("menuitem", { name: /在右侧打开/ }));
  expect(await screen.findByLabelText(/回测 分屏工作区/)).toBeInTheDocument();
});

test("provider keys are unknown, not missing, when the API is down", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify({ detail: "Quant API unavailable" }), { status: 503, headers: { "Content-Type": "application/json" } })));
  renderApp("/settings");

  expect(await screen.findByRole("heading", { name: "数据源密钥" })).toBeInTheDocument();
  expect(await screen.findByText("连接状态未知")).toBeInTheDocument();
  expect(screen.queryByText("未连接")).not.toBeInTheDocument();
});

test("the command palette opens an exact stock code, with its exchange", async () => {
  installFetchMock();
  renderApp("/");

  fireEvent.click(await screen.findByRole("button", { name: /^搜索股票/ }));
  const input = screen.getByRole("combobox", { name: /^搜索股票/ });
  // A bare Beijing code used to open as a Shenzhen one.
  fireEvent.change(input, { target: { value: "920819" } });
  fireEvent.keyDown(input, { key: "Enter" });

  expect(await screen.findByTitle("/stock-replay?symbol=920819.BJ")).toBeInTheDocument();
});

test("the arrow keys choose another hit than the stock whose code was typed", async () => {
  installFetchMock([{ type: "artifact", label: "产物", items: [{ id: "a1", label: "600519.csv", detail: "", path: "/runtime?query=600519.csv" }] }]);
  renderApp("/");

  fireEvent.click(await screen.findByRole("button", { name: /^搜索股票/ }));
  const input = screen.getByRole("combobox", { name: /^搜索股票/ });
  fireEvent.change(input, { target: { value: "600519" } });
  await screen.findByRole("option", { name: /600519\.csv/ });
  fireEvent.keyDown(input, { key: "ArrowDown" });
  fireEvent.keyDown(input, { key: "Enter" });
  expect(await screen.findByRole("heading", { name: "数据与产物" })).toBeInTheDocument();
});

test("a search hit says when its result is withdrawn, and opens its page", async () => {
  installFetchMock([{ type: "backtest", label: "回测", items: [{ id: "backtest_1", label: "v8/k50", detail: "2024-01-02 至 2026-05-15", path: "/backtests?run=backtest_1", standing: "withdrawn" }] }]);
  renderApp("/");

  fireEvent.click(await screen.findByRole("button", { name: /^搜索股票/ }));
  fireEvent.change(screen.getByRole("combobox", { name: /^搜索股票/ }), { target: { value: "k50" } });
  const hit = await screen.findByRole("option", { name: /v8\/k50/ });
  expect(hit).toHaveTextContent("作废");
  fireEvent.click(hit);
  expect(await screen.findByRole("heading", { name: "回测" })).toBeInTheDocument();
  expect(screen.queryByRole("dialog", { name: "搜索" })).not.toBeInTheDocument();
});

test("the palette's keyboard choice is announced", async () => {
  installFetchMock();
  renderApp("/");

  fireEvent.click(await screen.findByRole("button", { name: /^搜索股票/ }));
  const input = screen.getByRole("combobox", { name: /^搜索股票/ });
  const chosen = (): HTMLElement => document.getElementById(input.getAttribute("aria-activedescendant") ?? "") as HTMLElement;
  expect(chosen()).toHaveTextContent("今日总览");
  fireEvent.keyDown(input, { key: "ArrowDown" });
  expect(chosen()).toHaveTextContent("市场情报");
  expect(chosen()).toHaveAttribute("aria-selected", "true");
  fireEvent.keyDown(input, { key: "Enter" });
  expect(await screen.findByRole("heading", { name: "市场情报" })).toBeInTheDocument();
});
