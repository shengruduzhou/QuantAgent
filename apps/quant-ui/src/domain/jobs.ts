import type { JobSummary } from "../api/types";

/** Plain names for background jobs. An unknown command keeps its id. */
const COMMANDS: Record<string, string> = {
  "run-full-real-training-v7": "策略全流程",
  "search-factor-fusion": "因子融合搜索",
  "synthesize-factors-v7": "因子发现",
  "audit-nonlinear-factors": "非线性因子审计",
  "fetch-tickflow-daily": "下载日行情（TickFlow）",
  "fetch-tickflow-minute": "补分钟行情",
  "record-tickflow-quotes": "录制实时报价（TickFlow）",
  "record-tickflow-depth": "录制盘口快照",
  "data-manager-transfer": "导入或导出数据",
  "build-market-panel-v7": "构建行情面板（Qlib）",
  "build-akshare-market-panel-v7": "下载日行情（AkShare）",
  "build-labels-v7": "构建收益标签",
  "build-fundamentals-v7": "构建财务数据",
};

export const commandName = (commandId: string): string => COMMANDS[commandId] ?? commandId;

type Tone = "live" | "success" | "warning" | "danger" | undefined;

/** `rejected` is a research conclusion and `blocked` a refused setup: neither is a crash. */
const STATUS: Record<string, { label: string; tone: Tone }> = {
  queued: { label: "排队", tone: undefined },
  starting: { label: "启动中", tone: "live" },
  running: { label: "运行中", tone: "live" },
  paused: { label: "已暂停", tone: "warning" },
  cancelling: { label: "停止中", tone: "warning" },
  cancelled: { label: "已停止", tone: undefined },
  succeeded: { label: "完成", tone: "success" },
  rejected: { label: "研究否决", tone: undefined },
  blocked: { label: "配置无法执行", tone: "warning" },
  failed: { label: "失败", tone: "danger" },
};

export const jobStatus = (status: string): { label: string; tone: Tone } => STATUS[status] ?? { label: status, tone: "warning" };

const ACTIVE = new Set(["queued", "starting", "running", "paused", "cancelling"]);

/** The job still holds a live process: it can be paused, resumed or stopped. */
export const isActive = (job: JobSummary): boolean => ACTIVE.has(job.status);

const RECENT_MS = 7 * 24 * 3_600_000;

/** Old failures are history, not this morning's work: only the last week counts. */
export function recentFailures(jobs: JobSummary[], now = Date.now()): JobSummary[] {
  return jobs.filter((job) => job.status === "failed" && now - new Date(job.finishedAt ?? job.createdAt).getTime() < RECENT_MS);
}

export const jobProgress = (job: JobSummary): string => (job.progress == null ? "" : `${Math.round(job.progress * 100)}%`);

/** China time to the second, so every run gets a directory of its own. */
export const chinaStamp = (now: Date): string =>
  new Date(now.getTime() + 8 * 3_600_000).toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");
