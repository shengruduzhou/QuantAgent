import type { DatasetStatus, DeadlineStatus, PipelineStatus, StageState } from "../../api/operations";

export type Tone = "success" | "warning" | "danger" | "neutral";

export const PIPELINE: Record<PipelineStatus | "loading", { label: string; tone: Tone }> = {
  failed: { label: "失败", tone: "danger" },
  unknown: { label: "状态未知", tone: "warning" },
  degraded: { label: "部分完成", tone: "warning" },
  healthy: { label: "正常", tone: "success" },
  loading: { label: "读取中", tone: "neutral" },
};

export const STAGE: Record<StageState, { label: string; tone: Tone }> = {
  ok: { label: "完成", tone: "success" },
  partial: { label: "部分完成", tone: "warning" },
  incomplete: { label: "不完整", tone: "warning" },
  blocked: { label: "被上游阻塞", tone: "warning" },
  failed: { label: "失败", tone: "danger" },
  unknown: { label: "未知", tone: "warning" },
};

export const DATASET: Record<DatasetStatus, { label: string; tone: Tone }> = {
  stale: { label: "过期", tone: "danger" },
  late: { label: "落后", tone: "warning" },
  unknown: { label: "未知", tone: "warning" },
  current: { label: "最新", tone: "success" },
  snapshot: { label: "快照", tone: "neutral" },
};

export const DEADLINE: Record<DeadlineStatus, { label: string; tone: Tone }> = {
  expired: { label: "已过期", tone: "danger" },
  urgent: { label: "紧急", tone: "danger" },
  unknown: { label: "未知", tone: "warning" },
  soon: { label: "临近", tone: "warning" },
  ok: { label: "充足", tone: "success" },
};
