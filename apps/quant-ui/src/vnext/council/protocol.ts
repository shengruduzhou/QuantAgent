import type { CouncilFinding, CouncilReview, CouncilRoster, CouncilVerdict, StrategyValidation } from "../../api/types";

type Tone = "success" | "warning" | "danger" | "control";

export const VERDICT: Record<CouncilVerdict, { label: string; tone: Tone }> = {
  pass: { label: "通过", tone: "success" },
  warn: { label: "保留意见", tone: "warning" },
  blocked: { label: "否决", tone: "danger" },
  unknown: { label: "证据不足", tone: "control" },
};

export const DECISION: Record<CouncilReview["decision"]["state"], { label: string; tone: Tone }> = {
  PROMOTABLE: { label: "可以交人工复核", tone: "success" },
  PROMOTABLE_WITH_WARNINGS: { label: "有保留意见", tone: "warning" },
  INSUFFICIENT_EVIDENCE: { label: "证据不足", tone: "warning" },
  BLOCKED: { label: "否决", tone: "danger" },
};

/** Council v2: eleven roles, four phases, in this order. */
export const PHASES = [
  { label: "1 数据准入", roleIds: ["data_acquisition", "data_quality", "microstructure"] },
  { label: "2 研究验证", roleIds: ["factor_integrity", "model_validation", "fusion_search"] },
  { label: "3 组合落地", roleIds: ["portfolio_risk", "execution_realism"] },
  { label: "4 独立裁决", roleIds: ["challenger", "compliance", "governance"] },
] as const;

export const THRESHOLDS: Record<string, string> = {
  maxPbo: "过拟合概率（PBO）上限",
  minDeflatedSharpe: "DSR 下限",
  maxSpaPValue: "SPA 检验 p 值上限",
  minObservations: "样本外交易日下限",
  minFolds: "折数下限",
  maxDrawdown: "最大回撤上限",
  maxTurnover: "换手上限",
  minTransactionCostBps: "成本假设下限（基点）",
  minFactorCount: "因子数下限",
};

/** A person can turn missing evidence into a veto, never into clearance. */
export function effectiveVerdict(finding: CouncilFinding): CouncilVerdict {
  if (finding.verdict === "unknown" && finding.override?.verdict !== "blocked") return "unknown";
  return finding.override?.verdict ?? finding.verdict;
}

/** Every role once, in the order the protocol fixes. */
function allRoles(ids: string[]): boolean {
  const expected: string[] = PHASES.flatMap((phase) => [...phase.roleIds]);
  return ids.length === expected.length && ids.every((id, index) => id === expected[index]);
}

/** Whether a strategy preflight was made by the council this workstation knows. */
export function isCouncilV2(check: StrategyValidation): boolean {
  return check.councilProtocolVersion === 2 && /^[0-9a-f]{64}$/.test(check.councilPolicyFingerprint) && allRoles(check.decisionCouncil.map((role) => role.id));
}

/** Why this review must not be used, or "" when roster and review agree on protocol v2. */
export function contractIssue(roster: CouncilRoster, review: CouncilReview): string {
  if (roster.protocolVersion !== 2 || review.protocolVersion !== 2) return "裁决不是按第 2 版协议做的。";
  if (roster.policyFingerprint !== review.policyFingerprint) return "晋级标准在审查期间变了，请刷新后重试。";
  if (![roster, review].every(({ roles }) => allRoles(roles.map((role) => role.id)))) return "角色名单缺失、重复或顺序不对。";
  if (!allRoles(review.findings.map((finding) => finding.roleId))) return "没有收到全部 11 个角色的裁决。";
  return "";
}
