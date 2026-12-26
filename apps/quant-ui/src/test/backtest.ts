import type { BacktestSummary } from "../api/types";

/** A usable, unjudged backtest; tests override only what they are about. */
export function backtest(id: string, overrides: Partial<BacktestSummary> = {}): BacktestSummary {
  return {
    id, name: id, title: null, conclusion: null, standing: "unverified", standingReasons: ["没有预先登记的裁决"],
    startDate: "2020-01-02", endDate: "2025-08-29", namesHeld: 50, namesPerSignal: null, isReference: false, initialCash: 1_000_000,
    totalReturn: 0.5, annualReturn: 0.1, maxDrawdown: 0.2, sharpe: 0.8, calmar: 0.5, turnover: 0.1, tradeCount: 100, fillCount: 100,
    totalCost: 1_000, totalCostBasis: "all_fills_explicit_fees_plus_impact_plus_slippage", slippageCost: 400,
    benchmark: { mode: "universe_equal_weight", source: "baseline_protocol", annualizedReturn: 0.12, caveat: null },
    path: `runtime/reports/${id}`, trustClass: "research_only", trustNote: null, validationStatus: "verified", manifestPath: null,
    capabilities: { equity: true, trades: true }, timingSemantics: "delay1", timingCanonical: true, quarantineOverlap: [], preregistration: null, againstIndexes: null,
    ...overrides,
  };
}
