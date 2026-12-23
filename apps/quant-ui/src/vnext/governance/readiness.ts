export interface ReadinessCard {
  key: string;
  label: string;
  state: string;
  severity: string;
  reasons: string[];
  evidence: Record<string, unknown>;
}

const NAMES: Record<string, string> = {
  modelTrust: "可信的模型",
  brokerQuery: "券商账户查询",
  reconciliation: "券商对账",
  hostCertification: "实盘主机",
  killSwitch: "实盘熔断",
  targetRisk: "组合风控",
  orderRisk: "逐单风控",
  productArming: "实盘开关",
};

const STATES: Record<string, { label: string; tone?: "success" | "warning" | "danger" }> = {
  PASS: { label: "满足", tone: "success" },
  READY: { label: "满足", tone: "success" },
  CLEAN: { label: "满足", tone: "success" },
  CERTIFIED: { label: "满足", tone: "success" },
  CLEAR: { label: "满足", tone: "success" },
  ARMED: { label: "已打开", tone: "danger" },
  BLOCKED: { label: "不满足", tone: "danger" },
  KILLED: { label: "已触发", tone: "danger" },
  EXPIRED: { label: "证据过期", tone: "danger" },
  INVALID: { label: "证据无效", tone: "danger" },
  NOT_CERTIFIED: { label: "没有证据", tone: "warning" },
  NOT_CONFIGURED: { label: "没有证据", tone: "warning" },
  WIRED: { label: "没有验证", tone: "warning" },
  NOT_ARMED: { label: "已禁用" },
};

const value = (raw: string): string => (raw === "missing" ? "没有记录" : raw);

/** Reason codes of configs/live_model_trust.json and the certificates, in plain words. */
const REASONS: Array<[RegExp, (...parts: string[]) => string]> = [
  [/^status_not_live_accepted:(.+)$/, (status) => `登记状态是 ${value(status)}，没有获准实盘`],
  [/^trust_class_not_live_eligible:(.+)$/, (trust) => `可信等级是 ${trust === "likely_overfit" ? "很可能过拟合" : value(trust)}`],
  [/^fresh_oos_days_below_(.+):(.+)$/, (limit, days) => `没用过的样本外交易日 ${value(days).replace(/\.0$/, "")} 天，要求 ${limit} 天`],
  [/^final_holdout_reads_must_equal_1:(.+)$/, (reads) => `最终留出集读了 ${value(reads).replace(/\.0$/, "")} 次，只允许 1 次`],
  [/^pbo_above_(.+):(.+)$/, (limit, pbo) => `过拟合概率（PBO）${value(pbo)}，上限 ${limit}`],
  [/^dsr_probability_below_(.+):(.+)$/, (limit, dsr) => `校正后的 Sharpe 概率（DSR）${value(dsr)}，下限 ${limit}`],
  [/^spa_p_value_above_(.+):(.+)$/, (limit, p) => `优越性检验（SPA）p 值${p === "missing" ? "没有记录" : ` ${p}`}，上限 ${limit}`],
  [/^variant_c_not_proven$/, () => "没有用可成交口径（variant C）证明过"],
  [/^benchmark_excess_not_positive$/, () => "没有证明能跑赢基准"],
  [/^risk_capacity_gate_not_proven$/, () => "没有证明资金容量"],
  [/^selection_not_pre_registered$/, () => "选择过程没有预先登记"],
  [/^holdout_contamination_not_explicitly_false$/, () => "没有排除留出集被污染"],
  [/^strict_backtest_metric_semantics_mismatch:/, () => "回测用的是旧口径，不是现行的严格口径"],
  [/^runtime_evidence_missing:/, () => "从来没有生成过这份证据"],
  [/^runtime_evidence_invalid:(.+)$/, (error) => `证据读不出来（${error}）`],
  [/^wiring_presence_is_not_a_runtime_pass$/, () => "代码已接入，但没有运行证据证明它拦得住"],
  [/^product_policy_live_disabled$/, () => "产品策略禁用实盘，没有下单接口"],
  [/^certificate_expired$/, () => "证书已过期"],
];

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
