import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import type { JobSummary } from "../../api/types";
import { commandName, isActive, jobProgress, jobStatus, recentFailures } from "../../domain/jobs";
import { useApi } from "../../hooks/useApi";

export function JobsBrief(): JSX.Element {
  const jobs = useApi<JobSummary[]>(["global-activity-jobs"], "/jobs", undefined, { refetchInterval: 5_000, staleTime: 2_000 });
  const items = jobs.data?.data;
  const active = items?.filter(isActive) ?? [];
  const failed = items && !jobs.isError ? recentFailures(items) : [];
  return (
    <section className="atlas-surface" aria-labelledby="jobs-brief-title">
      <header className="atlas-surface-header"><h3 id="jobs-brief-title">后台任务</h3><Link className="ops-link" to="/runs">研究运行 <ArrowRight size={12} aria-hidden="true" /></Link></header>
      <ul className="ops-jobs">
        {jobs.isError ? <li role="alert">读不到任务列表：{jobs.error.message}</li> : !items ? <li>读取中</li> : null}
        {active.map((job) => <li key={job.id}><strong>{commandName(job.commandId)}</strong><span>{[job.stages?.at(-1)?.label ?? jobStatus(job.status).label, jobProgress(job)].filter(Boolean).join(" · ")}</span></li>)}
        {failed.map((job) => <li key={job.id}><strong>{commandName(job.commandId)}</strong><span className="ops-state" data-tone="danger">失败</span><span>{job.failure?.title ?? "查看任务日志"}</span></li>)}
        {items && !jobs.isError && !active.length && !failed.length ? <li>没有运行中的任务，最近 7 天也没有失败的任务。</li> : null}
      </ul>
    </section>
  );
}
