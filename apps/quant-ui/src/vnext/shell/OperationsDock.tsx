import { useMemo, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { CaretDown, CaretUp, ChartBar, ListMagnifyingGlass, TerminalWindow, WarningCircle, type Icon } from "@phosphor-icons/react";
import { apiDelete, apiPost } from "../../api/client";
import type { JobSummary, SystemResources } from "../../api/types";
import { commandName, isActive, jobProgress, jobStatus, recentFailures } from "../../domain/jobs";
import { useApi } from "../../hooks/useApi";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { chinaTime, formatNumber } from "../../utils/format";
import { PIPELINE } from "../operations/labels";
import type { WorkspaceDockTab } from "../workspace/types";

const TABS: Array<{ id: WorkspaceDockTab; label: string; icon: Icon }> = [
  { id: "tasks", label: "任务", icon: ListMagnifyingGlass },
  { id: "logs", label: "日志", icon: TerminalWindow },
  { id: "alerts", label: "告警", icon: WarningCircle },
  { id: "resources", label: "资源", icon: ChartBar },
];

interface OperationsDockProps {
  open: boolean;
  tab: WorkspaceDockTab;
  size: number;
  jobs: JobSummary[];
  operations: OperationsHealthView;
  setTab: (tab: WorkspaceDockTab) => void;
  toggle: () => void;
  setSize: (size: number) => void;
  openPath: (path: string) => void;
}

/** The research run this job produced, when it is one. */
function runPath(job: JobSummary): string | null {
  const run = job.outputPaths.map((path) => /\/runs\/(run_[0-9a-f]+)/.exec(path)?.[1]).find(Boolean);
  return run ? `/runs?run=${run}` : null;
}

function JobStatus({ job }: { job: JobSummary }): JSX.Element {
  const { label, tone } = jobStatus(job.status);
  return <span className="atlas-chip" data-tone={tone}>{label}</span>;
}

function JobRow({ job, selected, select, openPath }: { job: JobSummary; selected: boolean; select: () => void; openPath: (path: string) => void }): JSX.Element {
  const queryClient = useQueryClient();
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState("");
  const run = async (action: () => Promise<unknown>): Promise<void> => {
    setError("");
    try {
      await action();
      await queryClient.invalidateQueries({ queryKey: ["global-activity-jobs"] });
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "操作没有完成");
    }
  };
  const post = (action: string) => () => void run(() => apiPost(`/jobs/${job.id}/${action}`, {}));
  const active = isActive(job);
  const results = runPath(job);
  const stage = job.stages?.at(-1)?.label ?? job.stage;
  return (
    <li className="dock-job" aria-current={selected || undefined}>
      <button type="button" className="dock-job-main" onClick={select}>
        <JobStatus job={job} />
        <span><strong>{commandName(job.commandId)}</strong>{job.labels?.strategyName ? ` ${job.labels.strategyName}` : ""}<small>{[chinaTime(job.createdAt), active ? stage : job.failure?.title ?? job.message, active ? jobProgress(job) : null].filter(Boolean).join(" · ")}</small></span>
      </button>
      {confirming ? (
        <div className="dock-job-actions" role="group" aria-label="确认删除">
          <span>{active ? "停止任务，并删除" : "删除"}它的记录、日志和产物，不能恢复。</span>
          <button type="button" className="atlas-action" data-variant="danger" onClick={() => void run(() => apiDelete(`/jobs/${job.id}?deleteOutputs=true`))}>确认删除</button>
          <button type="button" className="atlas-action" onClick={() => setConfirming(false)}>保留</button>
        </div>
      ) : (
        <div className="dock-job-actions">
          {job.status === "running" ? <button type="button" className="atlas-action" onClick={post("pause")}>暂停</button> : null}
          {job.status === "paused" ? <button type="button" className="atlas-action" onClick={post("resume")}>继续</button> : null}
          {active ? <button type="button" className="atlas-action" onClick={post("cancel")}>停止</button> : null}
          {job.canRetry ? <button type="button" className="atlas-action" onClick={post("retry")}>重试</button> : null}
          {results ? <button type="button" className="atlas-action" onClick={() => openPath(results)}>查看结果</button> : null}
          <button type="button" className="atlas-action" onClick={() => setConfirming(true)}>删除</button>
        </div>
      )}
      {job.status === "paused" ? <p>暂停不会释放资源：进程仍占用内存和显存，要释放请停止任务。</p> : null}
      {error ? <p role="alert">{error}</p> : null}
    </li>
  );
}

const share = (value: number | null | undefined): string => (value == null ? "未知" : `${formatNumber(value, 0)}%`);

function Resources(): JSX.Element {
  const query = useApi<SystemResources>(["system-resources"], "/system/resources", undefined, { refetchInterval: 2_000 });
  const data = query.data?.data;
  return (
    <dl className="dock-resources">
      <div><dt>CPU</dt><dd>{share(data?.cpuPercent)}</dd></div>
      <div><dt>内存</dt><dd>{share(data?.memoryPercent)}</dd></div>
      {(data?.gpus ?? []).map((gpu) => (
        <div key={gpu.index}>
          <dt>GPU {gpu.index} {gpu.name}</dt>
          <dd>{share(gpu.utilizationPercent)}<small>显存 {gpu.memoryUsedMiB == null ? "未知" : `${formatNumber(gpu.memoryUsedMiB, 0)} / ${formatNumber(gpu.memoryTotalMiB, 0)} MiB`}{gpu.temperatureC == null ? "" : ` · ${gpu.temperatureC}°C`}</small></dd>
        </div>
      ))}
      {data && !data.gpus.length ? <div><dt>GPU</dt><dd>读不到<small>需要 GPU 的训练会拒绝启动</small></dd></div> : null}
    </dl>
  );
}

export function OperationsDock({ open, tab, size, jobs, operations, setTab, toggle, setSize, openPath }: OperationsDockProps): JSX.Element {
  const [selectedJobId, setSelectedJobId] = useState("");
  const selectedJob = jobs.find((job) => job.id === selectedJobId) ?? jobs[0];
  const logs = useApi<string[]>(["job-logs", selectedJob?.id], open && tab === "logs" && selectedJob ? `/jobs/${selectedJob.id}/logs` : null, { limit: 600 }, { refetchInterval: selectedJob && isActive(selectedJob) ? 2_000 : false });
  const activeCount = jobs.filter(isActive).length;
  const alerts = useMemo(() => [
    ...(operations.status === "healthy" || operations.status === "loading" ? [] : [{
      id: "pipeline",
      title: `每日纸面流水线：${PIPELINE[operations.status].label}`,
      detail: operations.error ?? operations.health?.pipeline.nextAction?.text ?? operations.health?.pipeline.reason ?? "",
      open: () => openPath("/"),
    }]),
    ...recentFailures(jobs).map((job) => ({
      id: job.id,
      title: `${commandName(job.commandId)}：${job.failure?.title ?? "任务失败"}`,
      detail: job.failure?.remediation ?? job.error ?? job.message ?? "没有记录原因，请看日志。",
      open: () => { setSelectedJobId(job.id); setTab("logs"); },
    })),
  ], [jobs, openPath, operations, setTab]);

  const beginResize = (event: React.PointerEvent<HTMLDivElement>): void => {
    event.currentTarget.setPointerCapture(event.pointerId);
    const move = (pointer: PointerEvent): void => setSize(window.innerHeight - pointer.clientY - 28);
    const end = (): void => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", end);
  };

  return (
    <section className={`vnext-operations-dock ${open ? "open" : "collapsed"}`} style={{ height: open ? `${size}px` : "32px" }} aria-label="任务与告警">
      {open ? <div className="vnext-dock-resizer" onPointerDown={beginResize} role="separator" aria-orientation="horizontal" aria-label="拖动调整面板高度" /> : null}
      <header>
        <div className="vnext-dock-tabs">
          {TABS.map(({ id, label, icon: TabIcon }) => (
            <button type="button" key={id} className={tab === id && open ? "active" : ""} aria-pressed={tab === id && open} onClick={() => setTab(id)}>
              <TabIcon size={14} aria-hidden="true" /> {label}
              {id === "tasks" && activeCount ? <em>{activeCount}</em> : null}
              {id === "alerts" && alerts.length ? <em className="warning">{alerts.length}</em> : null}
            </button>
          ))}
        </div>
        <div className="vnext-dock-summary">
          <span>不会发出真实委托</span>
          <button type="button" onClick={toggle} aria-expanded={open} aria-label={open ? "收起面板" : "展开面板"}>{open ? <CaretDown size={15} /> : <CaretUp size={15} />}</button>
        </div>
      </header>

      {open ? (
        <div className="vnext-dock-body" tabIndex={0}>
          {tab === "tasks" ? (jobs.length
            ? <ul className="dock-list">{jobs.slice(0, 80).map((job) => <JobRow key={job.id} job={job} selected={job.id === selectedJob?.id} select={() => setSelectedJobId(job.id)} openPath={openPath} />)}</ul>
            : <p className="dock-empty">没有任务记录。</p>) : null}

          {tab === "logs" ? (selectedJob ? (
            <div className="dock-logs">
              <ul>{jobs.slice(0, 40).map((job) => <li key={job.id}><button type="button" aria-pressed={job.id === selectedJob.id} onClick={() => setSelectedJobId(job.id)}>{commandName(job.commandId)}<small>{chinaTime(job.createdAt)} {jobStatus(job.status).label}</small></button></li>)}</ul>
              <pre tabIndex={0}>{logs.isPending ? "正在读取日志。" : logs.error ? `读不到日志：${logs.error.message}` : logs.data?.data.length ? logs.data.data.join("\n") : "这个任务没有留下日志。"}</pre>
            </div>
          ) : <p className="dock-empty">没有任务，所以没有日志。</p>) : null}

          {tab === "alerts" ? (alerts.length
            ? <ul className="dock-list">{alerts.map((alert) => <li key={alert.id}><button type="button" className="dock-alert" onClick={alert.open}><strong>{alert.title}</strong><small>{alert.detail}</small></button></li>)}</ul>
            : <p className="dock-empty">流水线正常，最近 7 天没有失败的任务。</p>) : null}

          {tab === "resources" ? <Resources /> : null}
        </div>
      ) : null}
    </section>
  );
}
