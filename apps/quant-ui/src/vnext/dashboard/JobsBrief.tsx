import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import type { JobSummary } from "../../api/types";
import { useApi } from "../../hooks/useApi";

const ACTIVE = ["queued", "starting", "running", "paused", "cancelling"];
const RECENT_MS = 7 * 24 * 3_600_000;

/** Old failures are history, not this morning's work: only the last week counts. */
export function recentFailures(jobs: JobSummary[], now = Date.now()): JobSummary[] {
  return jobs.filter((job) => job.status === "failed" && now - new Date(job.finishedAt ?? job.createdAt).getTime() < RECENT_MS);
}

export function JobsBrief(): JSX.Element {
  const jobs = useApi<JobSummary[]>(["global-activity-jobs"], "/jobs", undefined, { refetchInterval: 5_000, staleTime: 2_000 });
  const items = jobs.data?.data;
  const active = items?.filter((job) => ACTIVE.includes(job.status)) ?? [];
  const failed = items && !jobs.isError ? recentFailures(items) : [];
  return (
    <section className="atlas-surface" aria-labelledby="jobs-brief-title">
      <header className="atlas-surface-header"><h3 id="jobs-brief-title">后台任务</h3><Link className="ops-link" to="/settings?view=jobs">全部任务 <ArrowRight size={12} aria-hidden="true" /></Link></header>
      <ul className="ops-jobs">
        {jobs.isError ? <li role="alert">读不到任务列表：{jobs.error.message}</li> : !items ? <li>读取中</li> : null}
        {active.map((job) => <li key={job.id}><strong>{job.commandId}</strong><span>{job.stage ?? "运行中"}{job.progress == null ? "" : ` · ${Math.round(job.progress * 100)}%`}</span></li>)}
        {failed.map((job) => <li key={job.id}><strong>{job.commandId}</strong><span className="ops-state" data-tone="danger">失败</span><span>{job.failure?.title ?? "查看任务日志"}</span></li>)}
        {items && !jobs.isError && !active.length && !failed.length ? <li>没有运行中的任务，最近 7 天也没有失败的任务。</li> : null}
      </ul>
    </section>
  );
}
