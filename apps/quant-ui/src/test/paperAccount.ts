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
    totalSlippage: 87.5,
    latentDividendTax: 0,
    positions: { "600519.SH": 200, "000001.SZ": 3_000 },
    initialCash: 1_000_000,
    mode: { mode: "PAPER", live_trading_available: false },
    writable: true,
    holdings: [
      { symbol: "000001.SZ", name: "平安银行", industry: "银行", shares: 3_000, sellable: 0, averageCost: 11, price: 10.9, priceDate: "2026-09-30", value: 32_700, profit: -300, weight: 0.0327, delisted: null, writeOffDue: false },
      { symbol: "600519.SH", name: "贵州茅台", industry: "食品饮料", shares: 200, sellable: 200, averageCost: 1_500, price: 1_530, priceDate: "2026-09-29", value: 306_000, profit: 6_000, weight: 0.306, delisted: null, writeOffDue: false },
    ],
    corporateActions: [],
    shell: "cd /srv/quant && venv/bin/python3",
    progress: { nextSession: "2026-10-09", resultOn: "2026-10-12", calendarError: null, panelSession: "2026-09-30", closedSession: "2026-09-30", stocks: 3_639, stocksQuiet: 7, evidence: { session: "2026-09-30", unbooked: null, booked: true, snapshot: true, exDatesKnown: true, unread: [], today: false, lastSnapshot: "2026-09-30", nextSnapshot: "2026-10-09" }, snapshotByHand: true,
      costRates: { slippage: 0.0008, commission: 0.0003, leastCommission: 5, stampDuty: 0.0005, transferFee: 0.00001, impact: 0.001 }, waiting: 0, blocked: null, delistingNoticesError: null, workerError: null },
    accountIdentity: { portfolioId: "paper_api", initialCash: 1_000_000, accountInstanceId: "acct-7f3a9c21", identitySha256: "9b2c4e6f8a0d1c3e", identityPath: "runtime/paper_orders/canonical.account_identity.json", reasons: {} },
    riskState: riskState(risk),
    ...overrides,
  };
}
