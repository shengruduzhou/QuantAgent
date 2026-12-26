import { expect, test } from "vitest";
import type { PaperHolding } from "../../api/paperAccount";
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
  expect(row("max_drawdown", paperAccount({}, { drawdownFromPeak: 0.05 }))?.reading).toEqual({ kind: "measured", value: 0.05, used: 0.25, note: "2026-09-30 收盘" });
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

test("the largest shares come from the holdings at the last close, whatever the last check was", () => {
  const { holdings: [bank, liquor] } = paperAccount();
  const holdings = [{ ...bank, weight: 0.12 }, { ...liquor, weight: 0.2 }, { ...bank, symbol: "600036.SH", name: "招商银行", weight: 0.15 }];
  const reading = (id: string, rows: PaperHolding[] = holdings): unknown => buildVenueRuleRows([rule(id, 0.3)], paperAccount({ holdings: rows }, { lastPortfolioCheck: null }))[0].reading;
  expect(reading("max_industry_weight")).toMatchObject({ kind: "measured", value: 0.27, note: "银行，2026-09-30 收盘" });
  expect(reading("max_single_name_weight")).toMatchObject({ kind: "measured", value: 0.2, note: "贵州茅台，2026-09-30 收盘" });
  expect(reading("max_gross_exposure")).toMatchObject({ kind: "measured", value: 0.47, note: "2026-09-30 收盘" });
  expect(reading("max_gross_exposure", [])).toMatchObject({ kind: "measured", value: 0 });
  // One unknown share leaves the largest unknown.
  expect(reading("max_single_name_weight", [bank, { ...liquor, weight: null }])).toMatchObject({ kind: "unmeasured" });
  expect(reading("max_industry_weight", [bank, { ...liquor, industry: null }])).toEqual({ kind: "unmeasured", reason: "有持仓没有行业归属" });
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
