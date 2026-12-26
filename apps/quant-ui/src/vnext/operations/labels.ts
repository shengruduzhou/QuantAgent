import type { DatasetStatus, DeadlineStatus, PipelineStatus, StageState } from "../../api/operations";
import { t } from "../../i18n";

export type Tone = "success" | "warning" | "danger" | "neutral";

export const PIPELINE: Record<PipelineStatus | "loading", { label: string; tone: Tone }> = {
  failed: { label: t("失败"), tone: "danger" },
  unknown: { label: t("状态未知"), tone: "warning" },
  degraded: { label: t("部分完成"), tone: "warning" },
  healthy: { label: t("正常"), tone: "success" },
  loading: { label: t("读取中"), tone: "neutral" },
};

export const STAGE: Record<StageState, { label: string; tone: Tone }> = {
  ok: { label: t("完成"), tone: "success" },
  partial: { label: t("部分完成"), tone: "warning" },
  incomplete: { label: t("检查失败"), tone: "danger" }, // the completeness of the prices: the run went on, the check did not pass
  blocked: { label: t("前一步失败，没有运行"), tone: "warning" },
  failed: { label: t("失败"), tone: "danger" },
  unknown: { label: t("未知"), tone: "warning" },
};

export const DATASET: Record<DatasetStatus, { label: string; tone: Tone }> = {
  stale: { label: t("过期"), tone: "danger" },
  late: { label: t("落后"), tone: "warning" },
  unknown: { label: t("未知"), tone: "warning" },
  current: { label: t("最新"), tone: "success" },
  snapshot: { label: t("固定版本"), tone: "neutral" },
};

export const DEADLINE: Record<DeadlineStatus, { label: string; tone: Tone }> = {
  expired: { label: t("已过期"), tone: "danger" },
  urgent: { label: t("紧急"), tone: "danger" },
  unknown: { label: t("未知"), tone: "warning" },
  soon: { label: t("临近"), tone: "warning" },
  ok: { label: t("充足"), tone: "success" },
};
