import { apiGet } from "./client";
import type { ApiResponse } from "./types";
import { t } from "../i18n";

/**
 * `GET /api/paper/account` — the HTTP paper venue's account, replayed from its
 * canonical ledger, plus the venue risk engine's own view of that account.
 *
 * Contract (services/quant_api/services/paper_orders.py): every field the venue
 * has not measured is `null` and carries a machine reason under `reasons`.
 * A null is never a zero — the UI must render the reason, not "0%" or "pass".
 */

export interface PaperAccountIdentity {
  portfolioId: string;
  initialCash: number;
  accountInstanceId: string | null;
  identitySha256: string | null;
  identityPath: string;
  reasons: Record<string, string>;
}

export interface PaperKillSwitchRecord {
  scope: string;
  key?: string | null;
  reason: string;
  triggeredAt?: string | null;
}

export interface PaperKillSwitchState {
  active: boolean;
  scope: string | null;
  reason: string | null;
  triggeredAt: string | null;
  reduceOnly: boolean;
  switches: PaperKillSwitchRecord[];
}

export interface PaperSessionTurnover {
  session: string;
  notional: number;
  fractionOfNav: number | null;
  limit: number;
}

export type PaperIndustryLimitMode = "measured_with_map" | "refuse_unmeasured" | "opt_out";

export interface PaperIndustryLimit {
  limit: number;
  mode: PaperIndustryLimitMode | string;
  mapLoaded: boolean;
  mapSymbolCount: number;
  source: string | null;
  error: string | null;
}

export interface PaperRiskCheck {
  name: string;
  passed: boolean;
  detail?: string;
  limit?: unknown;
  measured?: unknown;
}

export interface PaperPortfolioDecision {
  verdict: string;
  approved: boolean;
  failed_checks: string[];
  decided_at: string;
  checks: PaperRiskCheck[];
}

/** `RiskLimits.to_dict()`: snake_case because it is the dataclass verbatim. */
export type PaperRiskLimits = Record<string, number | null>;

export interface PaperRiskState {
  riskEngineAttached: boolean;
  limits: PaperRiskLimits | null;
  killSwitch: PaperKillSwitchState;
  peakEquity: number | null;
  drawdownFromPeak: number | null;
  nav: number | null;
  sessionTurnover: PaperSessionTurnover | null;
  sessionStartEquity: number | null;
  /** A daily-loss breach stops buys for the rest of that session only. */
  dailyLossHalt?: { active: boolean; session: string | null; limitCny: number | null };
  unpriceableSymbols: string[];
  /** Null when no risk engine is attached (no limit is applied at all). */
  industryLimit: PaperIndustryLimit | null;
  lastPortfolioCheck: PaperPortfolioDecision | null;
  valuationMarks: { source: string; count: number };
  reasons: Record<string, string>;
}

export interface PaperOperatingMode {
  mode: string;
  live_trading_available: boolean;
  banner?: string;
}

export interface PaperAccount {
  cash: number;
  realisedPnl: number;
  totalFees: number;
  /** Shares held, by symbol. */
  positions: Record<string, number>;
  initialCash: number;
  mode: PaperOperatingMode;
  writable: boolean;
  /** Without a price source the interface refuses every order. */
  marketSourceAttached: boolean;
  accountIdentity: PaperAccountIdentity;
  riskState: PaperRiskState;
}

export const PAPER_ACCOUNT_PATH = "/paper/account";

export function fetchPaperAccount(signal?: AbortSignal): Promise<ApiResponse<PaperAccount>> {
  return apiGet<PaperAccount>(PAPER_ACCOUNT_PATH, undefined, signal);
}

/**
 * Plain-language text for the venue's machine reasons. An unknown code is shown
 * verbatim rather than guessed at.
 */
const REASON_TEXT: Array<[prefix: string, text: string]> = [
  ["no_identity_record", t("没有账户身份文件，组合和初始资金只是进程配置")],
  ["identity_record_unreadable", t("账户身份文件读不出来或校验失败")],
  ["no_risk_engine_attached", t("风险引擎没有接入")],
  ["no_equity_observation", t("风险引擎还没有观察到权益")],
  ["nav_unavailable", t("净值不可得，无法计算")],
  ["peak_equity_unavailable", t("没有历史最高权益，无法计算回撤")],
  ["no_session_observed_by_this_process", t("服务启动后还没有经过交易日")],
  ["no_session_start_valuation", t("没有当日开盘估值")],
  ["no_portfolio_check_run_in_this_process", t("服务启动后还没有检查过组合")],
  ["no_active_kill_switch", t("熔断没有触发")],
  ["unpriceable_positions", t("持仓缺少行情，净值算不出来")],
  ["no industry map", t("没有行业归属表，买入全部被拒")],
];

export function describeReason(reason: string | null | undefined): string | null {
  if (!reason) return null;
  for (const [prefix, text] of REASON_TEXT) {
    if (reason.startsWith(prefix)) return text;
  }
  return null;
}
