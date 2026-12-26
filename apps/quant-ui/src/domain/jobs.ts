import type { QueryClient } from "@tanstack/react-query";
import type { JobSummary } from "../api/types";
import { t } from "../i18n";
import { chinaTime, formatDuration } from "../utils/format";

/** What every list of jobs reads: `/jobs`, the one source of a job, in the language of the page. */
export const JOBS_QUERY = ["global-activity-jobs"];

/** Read again everything that shows a job. */
export const refreshJobs = (client: QueryClient): Promise<unknown> =>
  Promise.all([JOBS_QUERY, ["strategy-runs"], ["strategy-run"]].map((queryKey) => client.invalidateQueries({ queryKey })));

/** Plain names for the jobs a page can start. An unknown command keeps its id. */
const COMMANDS: Record<string, string> = {
  "run-full-real-training-v7": t("策略全流程"),
  "search-factor-fusion": t("因子融合搜索"),
  "synthesize-factors-v7": t("因子发现"),
  "fetch-tickflow-daily": t("下载日行情（TickFlow）"),
  "build-akshare-market-panel-v7": t("下载日行情（AkShare）"),
  "record-tickflow-quotes": t("录制实时报价（TickFlow）"),
  "data-manager-transfer": t("导入或导出数据"),
};

export const commandName = (commandId: string): string => COMMANDS[commandId] ?? commandId;

type Tone = "live" | "success" | "warning" | "danger" | undefined;

/** `rejected` is a research conclusion and `blocked` a refused setup: neither is a crash. */
const STATUS: Record<string, { label: string; tone: Tone }> = {
  queued: { label: t("排队"), tone: undefined },
  starting: { label: t("启动中"), tone: "live" },
  running: { label: t("运行中"), tone: "live" },
  paused: { label: t("已暂停"), tone: "warning" },
  cancelling: { label: t("停止中"), tone: "warning" },
  cancelled: { label: t("已停止"), tone: undefined },
  succeeded: { label: t("完成"), tone: "success" },
  rejected: { label: t("研究否决"), tone: undefined },
  blocked: { label: t("配置无法执行"), tone: "warning" },
  failed: { label: t("失败"), tone: "danger" },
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

/** When it was started, then how far it is, or why it ended and how long it took: one line for every list of jobs, so that two of them
 *  never tell another time. "Done" and "stopped" need no reason. */
export function jobLine(job: JobSummary): string {
  const reason = ["succeeded", "cancelled"].includes(job.status) ? null : job.failure?.title ?? job.message;
  const took = job.elapsedSeconds == null ? null : t("用时 {0}", formatDuration(job.elapsedSeconds));
  const rest = isActive(job) ? [job.stages?.at(-1)?.label ?? job.stage, jobProgress(job)] : [reason, took];
  return [chinaTime(job.createdAt), ...rest].filter(Boolean).join(" · ");
}

/** China time to the second, so every run gets a directory of its own. */
export const chinaStamp = (now: Date): string =>
  new Date(now.getTime() + 8 * 3_600_000).toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");
