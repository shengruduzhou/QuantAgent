import type { JobSummary } from "../../api/types";
import { isActive, jobProgress, jobStatus, recentFailures } from "../../domain/jobs";
import { useJobStream } from "../../hooks/useJobStream";
import { formatBytes, formatDuration, formatNumber } from "../../utils/format";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Fact } from "../workbench/parts";
import { JobControls } from "./JobControls";
import { t } from "../../i18n";

/** A stage may be silent for a while; ten minutes is worth a look, not a verdict. */
const QUIET_SECONDS = 600;
/** An exception can carry a whole data structure. Its start says what went wrong; the log keeps the rest. */
const EVIDENCE_LIMIT = 240;

export function JobChip({ job }: { job: JobSummary | null | undefined }): JSX.Element {
  if (!job) return <span className="atlas-chip" data-tone="warning">{t("任务记录已删除")}</span>;
  const { label, tone } = jobStatus(job.status);
  return <span className="atlas-chip" data-tone={tone}>{label}{isActive(job) ? ` ${jobProgress(job)}` : ""}</span>;
}

export function JobProgress({ job, lines, streamError }: { job: JobSummary; lines: string[]; streamError: string }): JSX.Element {
  const quiet = job.lastOutputAt ? (Date.now() - new Date(job.lastOutputAt).getTime()) / 1000 : null;
  return (
    <section className="atlas-surface" data-rail="live" aria-label={t("进度")}>
      <header className="atlas-surface-header"><h2>{t("进度")}</h2><small>{jobProgress(job)}</small></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts" data-columns="2">
          <Fact label={t("当前阶段")}>{job.stages?.at(-1)?.label ?? job.stage ?? t("还没有开始")}</Fact>
          <Fact label={t("已用时间")}>{formatDuration(job.elapsedSeconds)}</Fact>
          <Fact label={t("最近输出")}>{quiet === null ? t("还没有输出") : t("{0}前", formatDuration(quiet))}{quiet !== null && quiet > QUIET_SECONDS ? <small>{t("很久没有输出，请确认任务还在推进。")}</small> : null}</Fact>
          <Fact label={t("资源")}>{job.resources?.cpuPercent == null ? t("没有采样") : t("CPU {0}%，内存 {1}", formatNumber(job.resources.cpuPercent, 0), formatBytes(job.resources.rssBytes))}<small>{job.resources?.gpuMemoryMiB ? t("显存 {0} MiB", formatNumber(job.resources.gpuMemoryMiB, 0)) : t("没有占用显存")}</small></Fact>
        </dl>
        {job.adopted ? <TruthNotice>{t("服务重启后重新接管了这个任务。进程没有中断，进度来自它自己写的日志。")}</TruthNotice> : null}
        <pre className="log-view" tabIndex={0} aria-label={t("实时日志")}>{streamError || (lines.length ? lines.slice(-200).join("\n") : t("等待输出。"))}</pre>
      </div>
    </section>
  );
}

/** What went wrong and what to do. What the program wrote about it is folded: it is for whoever repairs it. */
export function JobFailure({ job, logOpen = false }: { job: JobSummary; logOpen?: boolean }): JSX.Element | null {
  const failure = job.failure;
  if (!failure) return null;
  const cut = failure.detail.length > EVIDENCE_LIMIT && failure.logTail.length > 0;
  return (
    <section className="atlas-surface" data-rail="danger" aria-label={t("失败原因")}>
      <header className="atlas-surface-header"><h2>{failure.title}</h2><small>{failure.exitCode == null ? t("退出码未知") : t("退出码 {0}", failure.exitCode)}</small></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts">
          <Fact label={t("下一步")}>{failure.remediation}</Fact>
        </dl>
        {job.exitStatusObserved === false ? <TruthNotice tone="warning">{t("没有观测到退出码，不能断定它是完成还是中断。上面的判断只依据日志。")}</TruthNotice> : null}
        <details open={logOpen}>
          <summary>{failure.logTail.length ? t("错误原文和日志最后 {0} 行", failure.logTail.length) : t("错误原文")}</summary>
          <p><code>{cut ? `${failure.detail.slice(0, EVIDENCE_LIMIT)}…` : failure.detail}</code>{cut ? <small>{" "}{t("全文在日志里。")}</small> : null}</p>
          {failure.logTail.length ? <pre className="log-view" tabIndex={0}>{failure.logTail.join("\n")}</pre> : null}
        </details>
      </div>
    </section>
  );
}

/** The last job a page launched, for as long as there is something to watch or repair. */
export function LastJob({ job }: { job: JobSummary | undefined }): JSX.Element | null {
  const { lines, error } = useJobStream(job && isActive(job) ? job.id : null);
  if (!job || !(isActive(job) || recentFailures([job]).length)) return null;
  return (
    <>
      {isActive(job) ? <JobProgress job={job} lines={lines} streamError={error} /> : <JobFailure job={job} />}
      <div className="atlas-row"><JobControls job={job} /></div>
    </>
  );
}
