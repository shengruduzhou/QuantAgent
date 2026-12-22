import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MarketIntelligencePage } from "./MarketIntelligencePage";

vi.mock("../../components/EChart", () => ({ EChart: ({ ariaLabel }: { ariaLabel?: string }) => <div role="img" aria-label={ariaLabel} /> }));

const REASON = "同花顺 Fuyao 未连接；请在服务端 .env 配置 HITHINK_FINANCE_API_KEY。";
const unavailable = { status: "unavailable", data: null, issues: [{ code: "market_provider_unavailable", message: REASON, recoverable: true }] };

function open(path: string, answers: Record<string, unknown>): void {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const match = Object.keys(answers).find((key) => url.includes(key));
    return new Response(JSON.stringify(match ? answers[match] : unavailable), { status: 200, headers: { "Content-Type": "application/json" } });
  }));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}><MarketIntelligencePage /></MemoryRouter>
    </QueryClientProvider>,
  );
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("MarketIntelligencePage", () => {
  it.each(["pulse", "sector", "financial", "funds"])("explains an unavailable source in the %s view and prints no zeros", async (view) => {
    open(`/market-intelligence?view=${view}`, {});
    expect(await screen.findByText(REASON)).toBeInTheDocument();
    expect(screen.queryByLabelText("决策指标")).not.toBeInTheDocument();
    expect(screen.queryByText(/^0( 日)?$/)).not.toBeInTheDocument();
  });

  it("separates a day without consecutive boards from a missing ladder, and a missing panel from an empty one", async () => {
    open("/market-intelligence", { "/market/intelligence": { status: "partial", issues: [{ code: "panel", message: "龙虎榜尚未生成", recoverable: true }], data: { panels: {
      limitPool: { timestamp: 1748102400000, pagination: { total: 126 }, item: [] },
      limitLadder: { item: [{ date: "20250620", boards: { two_board: [] } }, { date: "20250619", boards: { two_board: [{ board_num: 2 }] } }] },
      dragonAll: null,
    } } } });
    const strip = await screen.findByLabelText("决策指标");
    expect(within(strip).getByText("126")).toBeInTheDocument();
    expect(within(strip).getByText("无连板")).toBeInTheDocument();
    expect(within(strip).getByText("20250620")).toBeInTheDocument();
    expect(within(strip).getAllByText("—")).toHaveLength(2);
    expect(screen.getByRole("note")).toHaveTextContent("龙虎榜尚未生成");
  });

  it("does not count a constituent without a quote as flat", async () => {
    open("/market-intelligence?view=sector", {
      "/overview": { status: "available", data: { bars: [], constituentCount: 90, snapshots: [{ symbol: "A", changePercent: 1.5 }, { symbol: "B", changePercent: -2 }, { symbol: "C", changePercent: null }] } },
      "/market/indexes": { status: "available", data: { items: [{ thscode: "881101.TI", name: "种植业" }] } },
    });
    expect(await screen.findByText("1 / 1")).toBeInTheDocument();
    expect(screen.getByText("90 只成分中 2 只有报价")).toBeInTheDocument();
    expect(screen.getByText("+1.50%").closest("td")).toHaveAttribute("data-market", "up");
  });

  it("reads the documented fund fields and leaves an undisclosed period blank", async () => {
    open("/market-intelligence?view=funds", { "/market/funds/overview": { status: "available", data: { symbol: "510300.SH", panels: {
      profile: { item: [{ fund_name: "沪深300ETF" }] },
      nav: { item: [{ nav_date: 1752595200000, unit_nav: 4.07, adj_nav: 1.9 }] },
      returns: { item: [{ return_year: 19.66, peer_average_year: 12, rank_year: 615, rank_total_year: 4754, return_week: null }] },
      holdings: { item: [{ stock_name: "贵州茅台", thscode: "600519.SH", hold_ratio: 4.67, end_date_ms: 1767110400000 }] },
      holders: { item: [] },
    } } } });
    const returns = await screen.findByRole("group", { name: "区间收益" });
    expect(within(returns).getByText("+19.66%")).toBeInTheDocument();
    expect(within(returns).getByText("615 / 4754")).toBeInTheDocument();
    expect(within(within(returns).getByText("近 1 周").closest("tr") as HTMLElement).getAllByText("—")).toHaveLength(3);
    expect(screen.getByText("沪深300ETF · 510300.SH")).toBeInTheDocument();
    expect(screen.getByText("4.67%")).toBeInTheDocument();
    expect(screen.getByText("2025-12-31")).toBeInTheDocument();
  });

  it("switches view from the tabs", async () => {
    open("/market-intelligence", {});
    (await screen.findByRole("button", { name: "基金" })).click();
    await waitFor(() => expect(screen.getByLabelText("基金代码")).toBeInTheDocument());
  });
});
