import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";

/** The pages as an English reader opens them. What a page sends back must be what the server knows, not what the page shows. */
vi.hoisted(() => localStorage.setItem("quantagent.language", "en"));
vi.mock("../components/EChart", () => ({ EChart: ({ ariaLabel }: { ariaLabel: string }) => <div role="img" aria-label={ariaLabel} /> }));
import { MarketToday } from "../vnext/dashboard/MarketToday";
import { ModelInputsView } from "../vnext/factors/ModelInputs";
import { INPUTS } from "../test/modelInputs";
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
  expect(list.textContent).toContain("On our definitions it comes out the same as “Firm size”; one column is kept.");
  expect(list.textContent).toContain("We do not hold the data: cash.");
  expect(screen.getByRole("status", { name: "Result of the filters" }).textContent).toBe("Showing 5 items: 3 go in (5 columns), 1 merged into another, 1 left out.");
  expect(document.body.textContent).not.toMatch(/[\u4e00-\u9fff]/);
});
