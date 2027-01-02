import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";

/** The pages as an English reader opens them. What a page sends back must be what the server knows, not what the page shows. */
vi.hoisted(() => localStorage.setItem("quantagent.language", "en"));
vi.mock("../components/EChart", () => ({ EChart: ({ ariaLabel }: { ariaLabel: string }) => <div role="img" aria-label={ariaLabel} /> }));
import { KpiRow } from "../vnext/dashboard/KpiRow";
import { MarketToday } from "../vnext/dashboard/MarketToday";
import { EveningListView } from "../vnext/factors/EveningList";
import { ModelInputsView } from "../vnext/factors/ModelInputs";
import { evening, RESULT } from "../test/evening";
import { INPUTS } from "../test/modelInputs";
import { operationsHealth } from "../test/operationsHealth";
import { REGISTER } from "../test/register";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function show(page: ReactNode, routes: Record<string, unknown>): ReturnType<typeof vi.fn> {
  const fetch = vi.fn(async (input: RequestInfo | URL) => {
    const path = Object.keys(routes).find((route) => String(input).includes(route));
    return new Response(JSON.stringify({ status: "ready", data: path ? routes[path] : null, issues: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetch);
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter>{page}</MemoryRouter></QueryClientProvider>);
  return fetch;
}

const DAY = {
  date: "2026-12-24", mostTraded: [], sourcePath: "runtime/panel.parquet", wholeMarket: null, tracked: { stocks: 3, without: ["STAR", "Beijing"] },
  sessions: [{ date: "2026-12-24", stocks: 3, up: 1, down: 2, flat: 0, limitUp: 0, limitDown: 0, median: -0.01, valueTraded: 1e12 }],
  industries: { rows: [{ name: "汽车", label: "Automobiles", stocks: 2, up: 1, median: 0.01, valueTraded: 1e9 }], unclassified: 0, asOf: "2025-08-29" },
};

test("an industry is asked for by its own name and shown in English", async () => {
  const fetch = show(<MarketToday />, { [`/market/industries/${encodeURIComponent("汽车")}`]: [{ symbol: "600104.SH", name: "上汽集团", close: 18, change: 0.01, valueTraded: 1e8 }], "/market/day": DAY });
  fireEvent.click(await screen.findByRole("button", { name: /Automobiles/ }));
  expect(await screen.findByRole("link", { name: "上汽集团" })).toBeInTheDocument();
  expect(screen.getByRole("heading", { level: 3 })).toHaveTextContent("The 3 stocks tracked here (not included: STAR, Beijing)");
  expect(fetch.mock.calls.map(([url]) => String(url)).filter((url) => url.includes("industries"))).toEqual([expect.stringContaining(encodeURIComponent("汽车"))]);
});

test("the model's inputs are read in English, with the definitions' own words and no Chinese", async () => {
  show(<ModelInputsView />, { "/factors/model-inputs": INPUTS, "/register": REGISTER });
  const list = await screen.findByRole("table", { name: "Every item" });
  expect(list.textContent).toContain("Firm size");
  expect(list.textContent).toContain("It is the same column as list 1 B.1.1.1.");
  expect(list.textContent).toContain("We do not hold the data: cash.");
  expect(screen.getByRole("status", { name: "Result of the filters" }).textContent).toBe("Showing 7 items: 3 go in (5 columns), 2 merged into another, 2 left out.");
  expect(document.body.textContent).not.toMatch(/[\u4e00-\u9fff]/);
});

test("the evening list takes the English of each pair and translates neither", async () => {
  show(<EveningListView />, { "/factors/evening-list": evening({}, { state: "stopped", day: "2027-01-19", step: { zh: "取分钟线", en: "minute bars" } }), "/factors/model-result": RESULT, "/register": REGISTER });
  expect(await screen.findByRole("heading", { name: "List of the evening of 2027-01-12" })).toBeInTheDocument();
  const page = document.body.textContent ?? "";
  for (const said of ["Minute bars incomplete.", "One notice is missing.", "Late trades are not counted.", "an error stopped the program at: minute bars.", "4 stocks, 2 of them new", "top 1%", "so this is not independent confirmation", "This model has learned only from data up to 4 December 2024."]) expect(page).toContain(said);
  for (const once of ["This is not advice to buy or sell", "This model has learned only from data"]) expect(page.split(once).length).toBe(2);
  expect(page).not.toContain("This is no advice to trade");
  expect(page).not.toContain("分钟线不全");
});

/** Word for word: without "not a test" or "ahead of the comparison" the numbers would read as a return to be had. */
test("the auditor's estimate is said in English as an estimate, on the start page and in the line of the limits", async () => {
  const hybrid = { id: "ALPHA_C37", kind: "edge", title: "混合模型", question: "问", status: "effective", result: "有效。", excess: { point: 12.83, low: 6.45, high: 19.47 }, comparison: "等权组合", registration: "x.md", backtestId: null, limits: ["限制甲", "限制乙"], later: { low: 5, high: 7 } };
  const register = { ...REGISTER, questions: [hybrid] };
  show(<KpiRow operations={{ status: "failed", health: operationsHealth(), retry: () => undefined }} show={vi.fn()} />, { "/register": register });
  const tile = await screen.findByRole("link", { name: /^Gain over equal weight/ });
  await waitFor(() => expect(tile.textContent).toContain(" The auditor's estimate, not a test: from here on more likely 5 to 7 points a year ahead of the comparison."));
  cleanup();
  show(<EveningListView />, { "/factors/evening-list": evening(), "/factors/model-result": RESULT, "/register": register });
  expect(await screen.findByText("Registered limits (2); the auditor's estimate, not a test: from here on more likely 5 to 7 percentage points a year ahead", { selector: "summary" })).toBeTruthy();
});
