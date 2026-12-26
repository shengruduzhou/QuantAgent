import { ApiError, apiGet, apiPost } from "./client";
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
  /** The day a dated table ends. */
  asOf?: string | null;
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

/** A holding at the last price the account has gone through. */
export interface PaperHolding {
  symbol: string;
  name: string | null;
  industry: string | null;
  shares: number;
  sellable: number;
  averageCost: number;
  price: number | null;
  priceDate: string | null;
  value: number | null;
  profit: number | null;
  /** Share of the net value. */
  weight: number | null;
  /** The day its trading ended, from the exchanges' dated list. */
  delisted: string | null;
  /** It had a delisting period: the next session writes it off. */
  writeOffDue: boolean;
}

/** What an ex-date or a delisting did to a holding. */
export interface PaperCorporateAction {
  symbol: string;
  name: string | null;
  session: string;
  /** As announced; at the value of the price step, with nothing announced that explains it; or at nothing after a delisting period. */
  basis: "corporate_action" | "factor_value_equivalent" | "delisting_writeoff";
  /** Held before. */
  shares: number;
  cash: number;
  newShares: number;
  delistedOn: string | null;
  close: number | null;
}

/** What the last session that has ended still needs before it can be booked. */
export interface PaperEvidence {
  session: string;
  booked: boolean;
  snapshot: boolean;
  /** Whether every holding went ex on that session, and with what. */
  exDatesKnown: boolean;
  /** Holdings that went ex and whose dividend page nobody has read since. */
  unread: string[];
  /** The session was today: its snapshot can still be taken. */
  today: boolean;
  lastSnapshot: string | null;
  nextSnapshot: string | null;
}

/** Shares of the value of a fill; the least commission in CNY. */
export interface PaperCostRates { slippage: number; commission: number; leastCommission: number; stampDuty: number; transferFee: number; impact: number }

/** How far the account has come through the sessions, and what stops it. */
export interface PaperProgress {
  /** The session an order entered now is for. */
  nextSession: string | null;
  /** The weekday after it: around its noon the prices come in and the order is worked off, on a holiday too. Null without a session. */
  resultOn: string | null;
  calendarError: string | null;
  panelSession: string | null;
  closedSession: string | null;
  /** How many stocks an order can be entered for. */
  stocks: number;
  /** How many of them did not trade on the panel's last session. */
  stocksQuiet: number;
  waiting: number;
  /** Null while nothing is held. */
  evidence: PaperEvidence | null;
  /** No schedule takes the closing snapshots: every evening that something is held somebody has to, or the account stops. */
  snapshotByHand: boolean;
  costRates: PaperCostRates;
  /** Nothing says whether these holdings went ex on that session; of the ``unread`` ones only how remains to be read. */
  blocked: { session: string; symbols: string[]; unread: string[] } | null;
  /** Why nobody knows which stocks are in a delisting period. */
  delistingNoticesError: string | null;
  workerError: string | null;
}

export type PaperSide = "BUY" | "SELL";
export interface PaperReason { code: string; text: string }
export type PaperCostKind = "slippage" | "commission" | "stampDuty" | "transferFee" | "impact" | "dividendTax";

interface PaperEconomics {
  price: number;
  notional: number;
  costs: Record<PaperCostKind, number>;
  cash: number;
}

/** `GET /api/paper/orders/preview`: what an order would cost at the last close. */
export interface PaperPreview {
  symbol: string;
  name: string | null;
  side: PaperSide;
  quantity: number;
  limitPrice: number | null;
  session: string;
  sendable: boolean;
  /** What would keep the order from filling at that price. */
  refusals: PaperReason[];
  /** The daily prices, by which everything here is estimated and checked. */
  last: { close: number; date: string } | null;
  /** The closing snapshot of a later day, which the stock's page leads with; shown and not used. */
  newer: { close: number; date: string } | null;
  /** Per share, for an ex-date on that session; the estimate does not count it. */
  announced: { cash: number; newShares: number } | null;
  /** ``others`` waiting orders would fill up to that session as well; the cash after all of them. */
  estimate: (PaperEconomics & { quantity: number; cashAfter: number; others: number; cashAfterAll: number }) | null;
  /** The most shares, in whole lots, that nothing would refuse; only for a purchase that is too large. */
  most: number | null;
  industry: string | null;
  held: number;
  sellable: number;
}

/** `GET /api/paper/submissions`: an order entered here and what became of it. */
export interface PaperSubmission {
  idempotencyKey: string;
  runId: string;
  enteredAt: string;
  symbol: string;
  name: string | null;
  side: PaperSide;
  quantity: number;
  limitPrice: number | null;
  session: string;
  state: "waiting" | "filled" | "partly_filled" | "not_filled" | "refused" | "cancelled" | "interrupted";
  filledQuantity: number;
  why: PaperReason | null;
  cancellable: boolean;
  /** It still waits, for the prices of a session that has ended. */
  sessionOver: boolean;
  /** The day around whose noon a waiting order is worked off; null once it waits no more. */
  resultOn: string | null;
  /** What would keep a waiting order from filling at the last close, without the other waiting ones; null while nobody can tell. */
  expected: PaperReason[] | null;
  fill: PaperEconomics | null;
}

export interface PaperOrderDraft {
  /** Belongs to what was typed: sending the same draft twice is one order. */
  key: string;
  symbol: string;
  side: PaperSide;
  quantity: number;
  limitPrice: number | null;
  /** The session its estimate was for: when that has passed, the server refuses it instead of taking the next one. */
  tradeDate: string;
}

export interface PaperAccount {
  cash: number;
  realisedPnl: number;
  totalFees: number;
  totalSlippage: number;
  /** Due if everything were sold now; the net value does not deduct it. */
  latentDividendTax: number;
  /** Shares held, by symbol. */
  positions: Record<string, number>;
  initialCash: number;
  mode: PaperOperatingMode;
  writable: boolean;
  holdings: PaperHolding[];
  corporateActions: PaperCorporateAction[];
  progress: PaperProgress;
  /** What stands before a script of the repository to run it from any folder. */
  shell: string;
  accountIdentity: PaperAccountIdentity;
  riskState: PaperRiskState;
}

export const PAPER_ACCOUNT_PATH = "/paper/account";

export function fetchPaperAccount(signal?: AbortSignal): Promise<ApiResponse<PaperAccount>> {
  return apiGet<PaperAccount>(PAPER_ACCOUNT_PATH, undefined, signal);
}

/** The run "web" marks what a person entered here. */
export function sendPaperOrder({ key, ...order }: PaperOrderDraft): Promise<ApiResponse<unknown>> {
  return apiPost("/paper/orders", { ...order, idempotencyKey: key, signalId: `web-${key}`, runId: "web" });
}

export function cancelPaperOrder({ idempotencyKey, runId }: PaperSubmission): Promise<ApiResponse<unknown>> {
  return apiPost(`/paper/orders/${encodeURIComponent(idempotencyKey)}/cancel`, { idempotencyKey, runId });
}

/**
 * Plain-language text for the venue's machine reasons. An unknown code is shown
 * verbatim rather than guessed at.
 */
const REASON_TEXT: Array<[prefix: string, text: string]> = [
  ["no_identity_record", t("没有账户身份文件，初始资金是启动服务时设定的")],
  ["identity_record_unreadable", t("账户身份文件读不出来或校验失败")],
  ["no_risk_engine_attached", t("风险引擎没有接入")],
  ["no_equity_observation", t("风险引擎还没有读到净值")],
  ["nav_unavailable", t("净值不可得，无法计算")],
  ["peak_equity_unavailable", t("没有历史最高净值，无法计算回撤")],
  ["no_session_observed_by_this_process", t("服务启动后还没有经过交易日")],
  ["no_session_start_valuation", t("没有当日开盘估值")],
  ["no_portfolio_check_run_in_this_process", t("服务重启后还没有做过整体检查；每笔新委托仍会检查")],
  ["no_active_kill_switch", t("熔断没有触发")],
  ["unpriceable_positions", t("持仓缺少行情，净值算不出来")],
  ["no industry map", t("没有行业归属表，买入全部被拒")],
];

/** Whether a request was answered at all: without an answer nobody here knows what it did. */
export const unanswered = (error: Error): boolean => !(error instanceof ApiError) || error.status === 0 || error.status >= 500;
/** "平安银行（000001.SZ）", in a sentence: the name alone does not say which stock it is. */
export const stockWords = ({ symbol, name }: { symbol: string; name: string | null }): string => (name ? t("{0}（{1}）", name, symbol) : symbol);
/** Whether one of these refuses the order. A limit away from the market does not: the order waits, and fills if the price comes to it. */
export const refuses = (reasons: PaperReason[]): boolean => reasons.some(({ code }) => code !== "limit_not_reached");
export const inOneLine = (reasons: PaperReason[]): string => reasons.map(({ text }) => text).join(t("；"));
/** What stands against an order that was sent; nothing where nothing does. */
export const standsAgainst = (reasons: PaperReason[]): string =>
  (!reasons.length ? "" : refuses(reasons) ? t("按最近的收盘价会被拒绝：{0}。", inOneLine(reasons)) : t("{0}。", inOneLine(reasons)));
/** "invalid_lot: 股数不合规" without the code of the reason. */
export const inWords = (error: Error): string => error.message.replace(/^[a-z_]+: /, "");

export function describeReason(reason: string | null | undefined): string | null {
  if (!reason) return null;
  for (const [prefix, text] of REASON_TEXT) {
    if (reason.startsWith(prefix)) return text;
  }
  return null;
}
