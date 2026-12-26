import type { PaperAccount, PaperRiskState } from "../api/paperAccount";

export function riskState(overrides: Partial<PaperRiskState> = {}): PaperRiskState {
  return {
    riskEngineAttached: true,
    limits: { max_drawdown: 0.2, max_daily_loss_fraction: 0.05, max_daily_turnover: 2, max_single_name_weight: 0.1, max_industry_weight: 0.3, max_order_notional: 200_000 },
    killSwitch: { active: false, scope: null, reason: null, triggeredAt: null, reduceOnly: false, switches: [] },
    peakEquity: 1_050_000,
    drawdownFromPeak: 0.0476,
    nav: 1_000_000,
    sessionTurnover: { session: "2026-09-30", notional: 150_000, fractionOfNav: 0.15, limit: 2 },
    sessionStartEquity: 1_020_000,
    dailyLossHalt: { active: false, session: null, limitCny: 51_000 },
    unpriceableSymbols: [],
    industryLimit: { limit: 0.3, mode: "measured_with_map", mapLoaded: true, mapSymbolCount: 5_123, source: "runtime/sector_map.parquet", error: null },
    lastPortfolioCheck: { verdict: "APPROVED", approved: true, failed_checks: [], decided_at: "2026-09-30T07:00:00+00:00", checks: [] },
    valuationMarks: { source: "venue_last_observed", count: 3 },
    reasons: { killSwitch: "no_active_kill_switch" },
    ...overrides,
  };
}

export function paperAccount(overrides: Partial<PaperAccount> = {}, risk: Partial<PaperRiskState> = {}): PaperAccount {
  return {
    cash: 400_000,
    realisedPnl: -1_250,
    totalFees: 12.5,
    positions: { "600519.SH": 200, "000001.SZ": 3_000 },
    initialCash: 1_000_000,
    mode: { mode: "PAPER", live_trading_available: false },
    writable: true,
    marketSourceAttached: true,
    accountIdentity: { portfolioId: "paper_api", initialCash: 1_000_000, accountInstanceId: "acct-7f3a9c21", identitySha256: "9b2c4e6f8a0d1c3e", identityPath: "runtime/paper_orders/canonical.account_identity.json", reasons: {} },
    riskState: riskState(risk),
    ...overrides,
  };
}
