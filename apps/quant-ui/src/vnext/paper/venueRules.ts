import type { PaperAccount, PaperRiskLimits } from "../../api/paperAccount";
import { formatNumber, formatPercent } from "../../utils/format";
import { reasonText } from "./accountState";
import { t } from "../../i18n";

/** One limit of the paper venue, as `/api/risk/rules` lists it. */
export interface VenueRule {
  id: string;
  label: string;
  description: string;
  /** The code default; the running account's own limit wins over it. */
  threshold: number | null;
  unit: "fraction" | "cny" | null;
}

/**
 * What the account shows against a limit. A rule checked on every order has no
 * standing value, and an unmeasured one says why; neither is ever drawn as 0.
 */
export type Reading =
  | { kind: "measured"; value: number; used: number | null }
  | { kind: "per_order" }
  | { kind: "unmeasured"; reason: string };

export interface VenueRuleRow {
  rule: VenueRule;
  limit: string;
  /** False when the figure is only the code default. */
  limitFromAccount: boolean;
  /** Null when the account cannot be read. */
  enforced: boolean | null;
  reading: Reading;
}

/** Rule id to its key in `riskState.limits` (RiskLimits.to_dict()). */
const LIMIT_KEY: Record<string, keyof PaperRiskLimits> = { max_daily_loss: "max_daily_loss_fraction" };
const INSTRUMENT_RULE = "t_plus_one_and_price_limits";

export function formatLimit(value: number | null, unit: VenueRule["unit"]): string {
  if (value === null) return t("按规则");
  return unit === "cny" ? t("{0} 元", formatNumber(value, 0)) : formatPercent(value, Number.isInteger(Math.round(value * 10_000) / 100) ? 0 : 1);
}

/** The names of a portfolio check, in the words of the limits it checks. */
const CHECK: Record<string, string> = {
  book_priceable: t("持仓都有价格"), gross_exposure: t("总仓位"), concentration: t("单只股票"), industry: t("单个行业"), daily_loss: t("单日亏损"), drawdown: t("回撤"),
};

/** "concentration:600519.SH" → "单只股票 600519.SH"; an unknown name is shown as it is. */
export function checkName(code: string): string {
  const [name, subject = ""] = code.split(":");
  return `${CHECK[name] ?? name} ${subject}`.trim();
}

/** The largest value the last portfolio check measured under this name. */
function checked(account: PaperAccount, name: string): number | null {
  const values = (account.riskState.lastPortfolioCheck?.checks ?? [])
    .filter((check) => check.name === name || check.name.startsWith(`${name}:`))
    .flatMap((check) => (typeof check.measured === "number" ? check.measured : []));
  return values.length ? Math.max(...values) : null;
}

/** The loss since the session opened, as the engine compares it. */
export function sessionLoss({ riskState }: PaperAccount): number | null {
  const open = riskState.sessionStartEquity;
  return riskState.nav === null || open === null || open <= 0 ? null : Math.max(0, 1 - riskState.nav / open);
}

function measure(id: string, account: PaperAccount): Reading | number {
  const risk = account.riskState;
  const unmeasured = (key: string, fallback: string): Reading => ({ kind: "unmeasured", reason: reasonText(risk.reasons[key] ?? fallback) });
  if (id === INSTRUMENT_RULE) return { kind: "per_order" };
  if (!risk.riskEngineAttached) return unmeasured("riskEngine", "no_risk_engine_attached");
  switch (id) {
    case "max_drawdown":
      return risk.drawdownFromPeak ?? unmeasured("drawdownFromPeak", "nav_unavailable");
    case "max_daily_loss":
      return sessionLoss(account) ?? unmeasured(risk.nav === null ? "nav" : "sessionStartEquity", "nav_unavailable");
    case "max_daily_turnover":
      return risk.sessionTurnover?.fractionOfNav ?? unmeasured(risk.sessionTurnover ? "nav" : "sessionTurnover", "nav_unavailable");
    case "max_industry_weight":
      if (risk.industryLimit?.mode === "refuse_unmeasured") return unmeasured("industryLimit", "no industry map");
      return checked(account, "industry") ?? unmeasured("lastPortfolioCheck", "no_portfolio_check_run_in_this_process");
    case "max_single_name_weight":
      return checked(account, "concentration") ?? (risk.lastPortfolioCheck ? { kind: "per_order" } : unmeasured("lastPortfolioCheck", "no_portfolio_check_run_in_this_process"));
    case "max_gross_exposure":
      return checked(account, "gross_exposure") ?? unmeasured("lastPortfolioCheck", "no_portfolio_check_run_in_this_process");
    default:
      return { kind: "per_order" };
  }
}

export function buildVenueRuleRows(rules: VenueRule[], account: PaperAccount | undefined): VenueRuleRow[] {
  return rules.map((rule) => {
    const configured = account?.riskState.limits?.[LIMIT_KEY[rule.id] ?? rule.id];
    const limitFromAccount = typeof configured === "number";
    const limit = limitFromAccount ? configured : rule.threshold;
    const measured = account ? measure(rule.id, account) : { kind: "unmeasured" as const, reason: t("读不到纸面账户") };
    return {
      rule,
      limit: formatLimit(limit, rule.unit),
      limitFromAccount,
      enforced: account ? rule.id === INSTRUMENT_RULE || account.riskState.riskEngineAttached : null,
      reading: typeof measured === "number" ? { kind: "measured", value: measured, used: limit ? measured / limit : null } : measured,
    };
  });
}
