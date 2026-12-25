import { expect, test } from "vitest";
import { paperAccount, riskState } from "../../test/paperAccount";
import { buildVenueRuleRows, formatLimit, sessionLoss, type VenueRule } from "./venueRules";

const rule = (id: string, threshold: number | null, unit: VenueRule["unit"] = "fraction"): VenueRule => ({ id, label: id, description: "", threshold, unit });
const RULES = [rule("max_drawdown", 0.2), rule("max_daily_loss", 0.05), rule("max_order_notional", 200_000, "cny"), rule("max_industry_weight", 0.3), rule("t_plus_one_and_price_limits", null, null)];
const row = (id: string, account = paperAccount()) => buildVenueRuleRows(RULES, account).find((item) => item.rule.id === id);

test("the running account's own limit wins over the code default", () => {
  expect(row("max_drawdown", paperAccount({}, { limits: { max_drawdown: 0.15 } }))).toMatchObject({ limit: "15%", limitFromAccount: true });
  expect(row("max_drawdown", paperAccount({}, { limits: {} }))).toMatchObject({ limit: "20%", limitFromAccount: false });
  // The rule and the engine use different names for the same limit.
  expect(row("max_daily_loss", paperAccount({}, { limits: { max_daily_loss_fraction: 0.03 } }))).toMatchObject({ limit: "3%", limitFromAccount: true });
});

test("a reading is measured, checked per order, or unmeasured with its reason; never 0", () => {
  expect(row("max_drawdown", paperAccount({}, { drawdownFromPeak: 0.05 }))?.reading).toEqual({ kind: "measured", value: 0.05, used: 0.25 });
  expect(row("max_order_notional")?.reading).toEqual({ kind: "per_order" });
  expect(row("max_drawdown", paperAccount({}, { drawdownFromPeak: null, reasons: { drawdownFromPeak: "nav_unavailable" } }))?.reading)
    .toEqual({ kind: "unmeasured", reason: "净值不可得，无法计算" });
  // Without an industry map every buy is refused, so exposure is not "0% of 30%".
  expect(row("max_industry_weight", paperAccount({}, { industryLimit: { ...riskState().industryLimit!, mode: "refuse_unmeasured" } }))?.reading)
    .toEqual({ kind: "unmeasured", reason: "没有行业归属表，买入全部被拒" });
});

test("an unread account or a missing engine never reads as enforced", () => {
  const unread = buildVenueRuleRows(RULES, undefined);
  expect(unread.every((item) => item.enforced === null && item.reading.kind === "unmeasured")).toBe(true);
  const detached = paperAccount({}, { riskEngineAttached: false, limits: null, reasons: { riskEngine: "no_risk_engine_attached: no portfolio limit is applied" } });
  expect(row("max_drawdown", detached)).toMatchObject({ enforced: false, reading: { kind: "unmeasured", reason: "风险引擎没有接入" } });
});

test("the largest concentration in the last portfolio check is the reading", () => {
  const checks = [{ name: "industry:银行", passed: true, measured: 0.12 }, { name: "industry:食品", passed: true, measured: 0.21 }];
  const account = paperAccount({}, { lastPortfolioCheck: { verdict: "APPROVED", approved: true, failed_checks: [], decided_at: "2026-09-30T07:00:00Z", checks } });
  expect(row("max_industry_weight", account)?.reading).toMatchObject({ kind: "measured", value: 0.21 });
});

test("a gain on the day is a zero loss, and a missing opening value is unmeasured", () => {
  expect(sessionLoss(paperAccount({}, { nav: 980, sessionStartEquity: 1000 }))).toBeCloseTo(0.02);
  expect(sessionLoss(paperAccount({}, { nav: 1010, sessionStartEquity: 1000 }))).toBe(0);
  expect(sessionLoss(paperAccount({}, { sessionStartEquity: null }))).toBeNull();
});

test("limits are written in their own unit", () => {
  expect([formatLimit(0.3, "fraction"), formatLimit(0.125, "fraction"), formatLimit(2, "fraction"), formatLimit(200_000, "cny"), formatLimit(null, null)])
    .toEqual(["30%", "12.5%", "200%", "200,000 元", "按规则"]);
});
