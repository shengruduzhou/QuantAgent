import type { CouncilFinding, CouncilReview, CouncilRoster, CouncilVerdict, StrategyValidation } from "../../api/types";
import { t } from "../../i18n";

type Tone = "success" | "warning" | "danger" | "control";

export const VERDICT: Record<CouncilVerdict, { label: string; tone: Tone }> = {
  pass: { label: t("通过"), tone: "success" },
  warn: { label: t("保留意见"), tone: "warning" },
  blocked: { label: t("否决"), tone: "danger" },
  unknown: { label: t("证据不足"), tone: "control" },
};

export const DECISION: Record<CouncilReview["decision"]["state"], { label: string; tone: Tone }> = {
  PROMOTABLE: { label: t("可以交人工复核"), tone: "success" },
  PROMOTABLE_WITH_WARNINGS: { label: t("有保留意见"), tone: "warning" },
  INSUFFICIENT_EVIDENCE: { label: t("证据不足"), tone: "warning" },
  BLOCKED: { label: t("否决"), tone: "danger" },
};

/** Council v2: eleven roles, four phases, in this order. */
export const PHASES = [
  { label: t("1 数据准入"), roleIds: ["data_acquisition", "data_quality", "microstructure"] },
  { label: t("2 研究验证"), roleIds: ["factor_integrity", "model_validation", "fusion_search"] },
  { label: t("3 组合落地"), roleIds: ["portfolio_risk", "execution_realism"] },
  { label: t("4 独立裁决"), roleIds: ["challenger", "compliance", "governance"] },
] as const;

export const THRESHOLDS: Record<string, string> = {
  maxPbo: t("过拟合概率（PBO）上限"),
  minDeflatedSharpe: t("DSR 下限"),
  maxSpaPValue: t("SPA 检验 p 值上限"),
  minObservations: t("样本外交易日下限"),
  minFolds: t("折数下限"),
  maxDrawdown: t("最大回撤上限"),
  maxTurnover: t("换手上限"),
  minTransactionCostBps: t("成本假设下限（基点）"),
  minFactorCount: t("因子数下限"),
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
  if (roster.protocolVersion !== 2 || review.protocolVersion !== 2) return t("裁决不是按第 2 版协议做的。");
  if (roster.policyFingerprint !== review.policyFingerprint) return t("晋级标准在审查期间变了，请刷新后重试。");
  if (![roster, review].every(({ roles }) => allRoles(roles.map((role) => role.id)))) return t("智能体名单缺失、重复或顺序不对。");
  if (!allRoles(review.findings.map((finding) => finding.roleId))) return t("没有收到全部 11 个智能体的裁决。");
  return "";
}
