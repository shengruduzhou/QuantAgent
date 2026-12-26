import { t } from "../../i18n";
export interface ReadinessCard {
  key: string;
  label: string;
  state: string;
  severity: string;
  reasons: string[];
  evidence: Record<string, unknown>;
}

const NAMES: Record<string, string> = {
  modelTrust: t("可信的模型"),
  brokerQuery: t("券商账户查询"),
  reconciliation: t("券商对账"),
  hostCertification: t("实盘主机"),
  killSwitch: t("实盘熔断"),
  targetRisk: t("组合风控"),
  orderRisk: t("逐单风控"),
  productArming: t("实盘开关"),
};

const STATES: Record<string, { label: string; tone?: "success" | "warning" | "danger" }> = {
  PASS: { label: t("满足"), tone: "success" },
  READY: { label: t("满足"), tone: "success" },
  CLEAN: { label: t("满足"), tone: "success" },
  CERTIFIED: { label: t("满足"), tone: "success" },
  CLEAR: { label: t("满足"), tone: "success" },
  ARMED: { label: t("已打开"), tone: "danger" },
  BLOCKED: { label: t("不满足"), tone: "danger" },
  KILLED: { label: t("已触发"), tone: "danger" },
  EXPIRED: { label: t("证据过期"), tone: "danger" },
  INVALID: { label: t("证据无效"), tone: "danger" },
  NOT_CERTIFIED: { label: t("没有证据"), tone: "warning" },
  NOT_CONFIGURED: { label: t("没有证据"), tone: "warning" },
  WIRED: { label: t("没有验证"), tone: "warning" },
  NOT_ARMED: { label: t("已禁用") },
};

const value = (raw: string): string => (raw === "missing" ? t("没有记录") : raw);

/** Reason codes of configs/live_model_trust.json and the certificates, in plain words. */
const REASONS: Array<[RegExp, (...parts: string[]) => string]> = [
  [/^status_not_live_accepted:/, () => t("登记里没有获准实盘")],
  [/^trust_class_not_live_eligible:(.+)$/, (trust) => (trust === "likely_overfit" ? t("登记的评价是很可能过拟合") : t("登记的可信等级是 {0}", value(trust)))],
  [/^fresh_oos_days_below_(.+):(.+)$/, (limit, days) => t("没用过的样本外交易日 {0} 天，要求 {1} 天", value(days).replace(/\.0$/, ""), limit)],
  [/^final_holdout_reads_must_equal_1:(.+)$/, (reads) => t("最终留出集读了 {0} 次，只允许 1 次", value(reads).replace(/\.0$/, ""))],
  [/^pbo_above_(.+):(.+)$/, (limit, pbo) => t("过拟合概率（PBO）{0}，上限 {1}", value(pbo), limit)],
  [/^dsr_probability_below_(.+):(.+)$/, (limit, dsr) => t("校正后的 Sharpe 概率（DSR）{0}，下限 {1}", value(dsr), limit)],
  [/^spa_p_value_above_(.+):(.+)$/, (limit, p) => (p === "missing" ? t("优越性检验（SPA）的 p 值没有记录，上限 {0}", limit) : t("优越性检验（SPA）的 p 值是 {0}，上限 {1}", p, limit))],
  [/^variant_c_not_proven$/, () => t("没有用真实可成交的口径证明过")],
  [/^benchmark_excess_not_positive$/, () => t("没有证明能跑赢基准")],
  [/^risk_capacity_gate_not_proven$/, () => t("没有证明资金容量")],
  [/^selection_not_pre_registered$/, () => t("选择过程没有预先登记")],
  [/^holdout_contamination_not_explicitly_false$/, () => t("没有排除留出集被污染")],
  [/^strict_backtest_metric_semantics_mismatch:/, () => t("回测用的是旧口径，不是现行的严格口径")],
  [/^runtime_evidence_missing:/, () => t("从来没有生成过这份证据")],
  [/^runtime_evidence_invalid:(.+)$/, (error) => t("证据读不出来（{0}）", error)],
  [/^wiring_presence_is_not_a_runtime_pass$/, () => t("代码已接入，但没有运行证据证明它拦得住")],
  [/^product_policy_live_disabled$/, () => t("产品策略禁用实盘，没有实盘的下单接口")],
  [/^certificate_expired$/, () => t("证书已过期")],
];

/** What would clear a condition, and whose move it is. */
const NEXT: Record<string, string> = {
  modelTrust: t("研究：先有一个策略通过盲测。"),
  brokerQuery: t("你决定接入哪家券商，再由工程接入账户查询。"),
  reconciliation: t("接入券商之后，由工程每日对账。"),
  hostCertification: t("工程：在准备用的实盘主机上做一次认证。"),
  killSwitch: t("工程：演练一次熔断，留下记录。"),
  targetRisk: t("工程：演练一次超限组合，留下拦截记录。"),
  orderRisk: t("工程：演练一次超限委托，留下拦截记录。"),
  productArming: t("这个版本没有实盘功能，页面上打不开。要做，需要你决定，再单独开发和审核。"),
};

export function readinessNext(card: ReadinessCard): string {
  return NEXT[card.key] ?? t("未知");
}

export function readinessName(card: ReadinessCard): string {
  return NAMES[card.key] ?? card.label;
}

/** A state this page does not know is shown verbatim and never as satisfied. */
export function readinessState(card: ReadinessCard): { label: string; tone?: "success" | "warning" | "danger" } {
  return STATES[card.state] ?? { label: card.state, tone: "warning" };
}

export function readinessReason(code: string): string {
  for (const [pattern, text] of REASONS) {
    const match = pattern.exec(code);
    if (match) return text(...match.slice(1));
  }
  return code;
}

export function readinessSource(card: ReadinessCard): string | null {
  const path = ["manifest", "certificate", "stateFile", "path"].map((key) => card.evidence[key]).find((item) => typeof item === "string");
  return typeof path === "string" ? path.replace(/^repo\//, "") : null;
}

const RANK: Record<string, number> = { danger: 0, warning: 1, none: 2, success: 3 };

export function worstFirst(cards: ReadinessCard[]): ReadinessCard[] {
  const rank = (card: ReadinessCard): number => RANK[readinessState(card).tone ?? "none"];
  return [...cards].sort((left, right) => rank(left) - rank(right));
}
