import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Link, MemoryRouter, useLocation, useNavigate } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import { App } from "../../App";
import { farBelow } from "../../test/farBelow";
import { operationsHealth } from "../../test/operationsHealth";
import { paperAccount } from "../../test/paperAccount";
import { SecondPane } from "./SecondPane";

vi.mock("../../components/EChart", () => ({ EChart: () => <div data-testid="chart" /> }));

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

/** The browser's own address, and its Back button. */
function Browser(): JSX.Element {
  const { pathname, search, hash } = useLocation();
  const navigate = useNavigate();
  return <><output data-testid="browser">{pathname + search + hash}</output><button type="button" onClick={() => navigate(-1)}>browser back</button></>;
}

const tab = (id: string, path: string, pinned = false): object => ({ id, path, moduleId: "x", title: "x", pinned, createdAt: 1 });

/** The workstation with `shown` in the second pane and `reading` in the main one. */
function split(reading: string, shown: string, tabs: object[]): void {
  window.localStorage.setItem("quantagent.workstation.vnext.v2", JSON.stringify({ version: 3, activeTabId: reading, split: { tabId: shown, direction: "right" }, tabs }));
  const path = (tabs as Array<{ id: string; path: string }>).find((item) => item.id === reading)!.path;
  const found = { query: "", groups: [{ type: "stock", items: [{ id: "600519.SH", type: "stock", label: "贵州茅台 600519.SH" }] }] };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const data = url.includes("/operations/health") ? operationsHealth() : url.includes("/paper/account") ? paperAccount() : url.includes("/api/search") ? found : url.includes("/jobs") ? [] : null;
    // Anything else stays unanswered: an answer in the wrong shape breaks a page a moment after it is there.
    if (!data && !url.includes("/market/")) return new Promise<Response>(() => undefined);
    return new Response(JSON.stringify({ status: data ? "ready" : "unavailable", data, issues: [] }), { status: 200 });
  }));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}><App /><Browser /></MemoryRouter>
    </QueryClientProvider>,
  );
}

const main = (): HTMLElement => document.querySelector<HTMLElement>(".vnext-workspace-pane.primary")!;
const second = (): HTMLElement => document.querySelector<HTMLElement>(".vnext-workspace-pane.secondary")!;
/** The address of the second pane, as its header writes it. */
const secondAt = (): string => second().querySelector(".vnext-split-header code")!.textContent ?? "";
const browser = (): string => screen.getByTestId("browser").textContent ?? "";
const tabs = (): string[] => [...document.querySelectorAll<HTMLElement>(".vnext-tab-main")].map((button) => button.title);
const view = async (pane: () => HTMLElement, name: string): Promise<void> => {
  fireEvent.click(await within(pane()).findByRole("button", { name }));
};
const rail = async (title: RegExp): Promise<void> => {
  fireEvent.click(within(await screen.findByLabelText("QuantAgent 模块栏")).getByTitle(title));
};

test("a stock searched in the second pane is shown there, and the main pane stays", async () => {
  split("a", "b", [tab("a", "/help"), tab("b", "/stock-replay")]);
  const input = await within(second()).findByLabelText("证券代码或名称");
  fireEvent.change(input, { target: { value: "000001.sz" } });
  fireEvent.click(within(second()).getByRole("button", { name: "查询" }));
  await waitFor(() => expect(secondAt()).toBe("/stock-replay?symbol=000001.SZ"));
  expect(within(main()).getByRole("heading", { level: 1, name: "帮助中心" })).toBeInTheDocument();
  expect(browser()).toBe("/help");
  expect(tabs()).toEqual(["/help", "/stock-replay?symbol=000001.SZ"]);
});

test("a saved second pane with a bare code is looked up without a click, and only it changes", async () => {
  split("a", "b", [tab("a", "/help"), tab("b", "/stock-replay?symbol=600519")]);
  await waitFor(() => expect(secondAt()).toBe("/stock-replay?symbol=600519.SH"));
  expect(within(main()).getByRole("heading", { level: 1, name: "帮助中心" })).toBeInTheDocument();
  expect(browser()).toBe("/help");
});

test("a link and a page's own tabs stay in the second pane, and Back goes on belonging to the main one", async () => {
  split("a", "b", [tab("a", "/settings"), tab("b", "/help")]);
  await rail(/^回测 · /); // the main pane has something to go back from
  await waitFor(() => expect(browser()).toBe("/backtests"));
  fireEvent.click(await within(second()).findByRole("link", { name: "研究用的数据从哪里来" }));
  expect(await within(second()).findByRole("heading", { level: 1, name: "数据与产物" })).toBeInTheDocument();
  expect(secondAt()).toBe("/runtime?view=sources");
  expect(second()).toHaveAccessibleName("数据与产物 分屏工作区");
  await view(second, "清理");
  await waitFor(() => expect(secondAt()).toBe("/runtime?view=cleanup"));
  expect(browser()).toBe("/backtests");
  expect(tabs()).toContain("/help"); // the page it left has its tab as before
  fireEvent.click(screen.getByRole("button", { name: "browser back" }));
  await waitFor(() => expect(browser()).toBe("/settings"));
  expect(secondAt()).toBe("/runtime?view=cleanup");
});

test("a pinned tab in the second pane keeps its address: another one opens in a tab of its own there", async () => {
  split("a", "b", [tab("a", "/help"), tab("b", "/runtime?view=sources", true)]);
  await view(second, "清理");
  await waitFor(() => expect(secondAt()).toBe("/runtime?view=cleanup"));
  expect(tabs()).toEqual(["/help", "/runtime?view=sources", "/runtime?view=cleanup"]);
  expect(browser()).toBe("/help");
});

test("a tab shown in both panes is left as it is by the pane that goes elsewhere", async () => {
  split("b", "b", [tab("b", "/runtime?view=sources")]);
  await view(second, "清理");
  await waitFor(() => expect(secondAt()).toBe("/runtime?view=cleanup"));
  expect(browser()).toBe("/runtime?view=sources");
  expect(tabs()).toEqual(["/runtime?view=sources", "/runtime?view=cleanup"]);
  cleanup();

  split("b", "b", [tab("b", "/runtime?view=sources")]);
  await view(main, "清理");
  await waitFor(() => expect(browser()).toBe("/runtime?view=cleanup"));
  expect(secondAt()).toBe("/runtime?view=sources");
  expect(tabs()).toEqual(["/runtime?view=sources", "/runtime?view=cleanup"]);
});

test("the side bar does not take the second pane's tab, also when that holds the page's bare address", async () => {
  split("a", "b", [tab("a", "/help"), tab("b", "/runtime")]);
  await rail(/^数据与产物 · /);
  await view(main, "清理");
  await waitFor(() => expect(browser()).toBe("/runtime?view=cleanup"));
  expect(secondAt()).toBe("/runtime");
  expect(tabs()).toEqual(["/help", "/runtime", "/runtime?view=cleanup"]);
});

test("a #block followed in the second pane scrolls that pane, also when the main one has a block of the same name", async () => {
  farBelow(["block"]);
  const open = vi.fn();
  const block = <section id="block">the block</section>;
  render(
    <MemoryRouter>
      <main className="vnext-workspace-pane primary" style={{ overflowY: "auto" }}>{block}</main>
      <SecondPane path="/page" open={open} label="second"><Link to="#block">go</Link>{block}</SecondPane>
    </MemoryRouter>,
  );
  second().style.overflowY = "auto";
  fireEvent.click(screen.getByText("go"));
  await waitFor(() => expect(second().scrollTop).toBe(1_992));
  expect(main().scrollTop).toBe(0);
  expect(second().contains(document.activeElement)).toBe(true);
  expect(open).toHaveBeenCalledWith("/page#block");
  second().scrollTop = 0; // a second press on the same link goes there again
  fireEvent.click(screen.getByText("go"));
  await waitFor(() => expect(second().scrollTop).toBe(1_992));
});

test("a reload keeps the main pane's tab of a page that the second pane shows as well", async () => {
  split("h", "c", [tab("b", "/runtime?view=sources"), tab("c", "/runtime?view=cleanup"), tab("h", "/help")]);
  await within(main()).findByRole("heading", { level: 1, name: "帮助中心" });
  expect(tabs()).toEqual(["/runtime?view=sources", "/runtime?view=cleanup", "/help"]);
});

test("closing the main pane's tab never falls back to the second pane's", async () => {
  split("m", "s", [tab("home", "/", true), tab("s", "/backtests?run=1"), tab("m", "/help")]);
  fireEvent.click(await screen.findByRole("button", { name: "关闭 帮助中心" }));
  await waitFor(() => expect(browser()).toBe("/"));
  expect(main()).toHaveAccessibleName("今日总览 主工作区");
  expect(secondAt()).toBe("/backtests?run=1");
  cleanup();

  split("m", "s", [tab("s", "/backtests?run=1"), tab("m", "/help")]); // nothing else to go to
  fireEvent.click(await screen.findByRole("button", { name: "关闭 帮助中心" }));
  await waitFor(() => expect(main()).toHaveAccessibleName("今日总览 主工作区"));
  expect(tabs()).toEqual(["/backtests?run=1", "/"]);
  expect(secondAt()).toBe("/backtests?run=1");
  cleanup();

  split("m", "home", [tab("home", "/", true), tab("m", "/help")]); // the start page is what the second pane shows
  fireEvent.click(await screen.findByRole("button", { name: "关闭 帮助中心" }));
  await waitFor(() => expect(main()).toHaveAccessibleName("今日总览 主工作区"));
  expect(tabs()).toEqual(["/", "/"]);
  expect(screen.getAllByRole("button", { name: "关闭 今日总览" })).toHaveLength(1); // the new one can be closed again
});
