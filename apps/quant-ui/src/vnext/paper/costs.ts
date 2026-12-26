import type { PaperCostKind, PaperCostRates } from "../../api/paperAccount";
import { formatNumber } from "../../utils/format";
import { t } from "../../i18n";

type Costs = Record<PaperCostKind, number>;

/** What is paid in cash on top of the value of a fill. Slippage is not in it: it has moved the price already. */
const PAID: Record<Exclude<PaperCostKind, "slippage">, string> = {
  commission: t("佣金"), stampDuty: t("印花税"), transferFee: t("过户费"), impact: t("冲击成本"), dividendTax: t("红利税"),
};
const kinds = Object.keys(PAID) as Array<keyof typeof PAID>;

export const paid = (costs: Costs): number => kinds.reduce((sum, kind) => sum + costs[kind], 0);
/** "佣金 5.00、过户费 0.10", without the kinds that cost nothing. */
export const paidKinds = (costs: Costs): string =>
  kinds.filter((kind) => costs[kind] >= 0.005).map((kind) => `${PAID[kind]} ${formatNumber(costs[kind])}`).join(t("、"));

const share = (rate: number): string => `${Number((rate * 100).toPrecision(3))}%`;
/** How each of them is worked out, and where it shows. */
export const costRules = (rates: PaperCostRates): string[] => [
  t("滑点：买入按收盘价上浮 {0} 成交，卖出按收盘价下浮 {0} 成交；已经含在成交价里，不再另扣。", share(rates.slippage)),
  t("佣金：成交金额的 {0}，每笔最低 {1} 元。", share(rates.commission), formatNumber(rates.leastCommission, 0)),
  t("印花税：只有卖出收，成交金额的 {0}。过户费：买卖都收，成交金额的 {1}。", share(rates.stampDuty), share(rates.transferFee)),
  t("冲击成本：大单自己会推动价格。按成交金额的 {0} 乘以“占当天成交量的比例”的平方根算，另从现金里扣，不改成交价。", share(rates.impact)),
  t("红利税：卖出时补扣，持有不超过一个月扣分红的 20%，不超过一年扣 10%，更久不扣。"),
  t("各项分别四舍五入到分，相加可能和合计差 0.01 元。"),
];
