import { useMemo, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  Bell,
  CaretDown,
  CaretUp,
  ChartBar,
  ArrowClockwise,
  ListMagnifyingGlass,
  Pause,
  Play,
  Pulse,
  TerminalWindow,
  WarningCircle,
  XCircle,
} from "@phosphor-icons/react";
import { apiDelete, apiPost } from "../../api/client";
import type { JobSummary, SystemResources } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import type { JobEventStreamState } from "../../hooks/useJobEvents";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { formatDate } from "../../utils/format";
import { recentFailures } from "../dashboard/JobsBrief";
import { PIPELINE } from "../operations/labels";
import type { WorkspaceDockTab } from "../workspace/types";

/** A job holding a live process: it can still be paused, resumed or stopped. */
const ACTIVE_STATUSES = ["queued", "starting", "running", "paused", "cancelling"];

const dockTabs: Array<{ id: WorkspaceDockTab; label: string; icon: typeof Bell }> = [
  { id: "tasks", label: "任务", icon: ListMagnifyingGlass },
  { id: "logs", label: "日志", icon: TerminalWindow },
  { id: "alerts", label: "告警", icon: WarningCircle },
  { id: "events", label: "事件", icon: Pulse },
  { id: "resources", label: "资源", icon: ChartBar },
];

interface OperationsDockProps {
  open: boolean;
  tab: WorkspaceDockTab;
  size: number;
  jobs: JobSummary[];
  operations: OperationsHealthView;
  realtime: JobEventStreamState;
  setTab: (tab: WorkspaceDockTab) => void;
  toggle: () => void;
  setSize: (size: number) => void;
  openPath: (path: string) => void;
}

export function OperationsDock({ open, tab, size, jobs, operations, realtime, setTab, toggle, setSize, openPath }: OperationsDockProps): JSX.Element {
  const queryClient = useQueryClient();
  const [selectedJobId, setSelectedJobId] = useState(jobs[0]?.id ?? "");
  const [cancelError, setCancelError] = useState("");
  const selectedJob = jobs.find((job) => job.id === selectedJobId) ?? jobs[0];
  const logs = useApi<string[]>(["vnext-job-logs", selectedJob?.id], open && tab === "logs" && selectedJob ? `/jobs/${selectedJob.id}/logs` : null, { limit: 600 }, { refetchInterval: selectedJob && ["queued", "starting", "running"].includes(selectedJob.status) ? 2_000 : false });
  const resources = useApi<SystemResources>(["vnext-system-resources"], open && tab === "resources" ? "/system/resources" : null, undefined, { refetchInterval: 1_000 });
  const activeCount = jobs.filter((job) => ACTIVE_STATUSES.includes(job.status)).length;
  const alerts = useMemo(() => [
    ...(operations.status === "healthy" || operations.status === "loading" ? [] : [{
      id: "pipeline",
      title: `每日纸面流水线：${PIPELINE[operations.status].label}`,
      detail: operations.error ?? operations.health?.pipeline.nextAction?.text ?? operations.health?.pipeline.reason ?? "",
      path: "/",
    }]),
    ...recentFailures(jobs).map((job) => ({
      id: job.id,
      title: job.failure?.title ?? job.commandId,
      detail: job.failure?.remediation ?? job.error ?? job.message ?? "任务失败，没有记录原因",
      path: job.labels?.strategyId ? "/runs" : `/training?job=${job.id}`,
    })),
  ], [jobs, operations]);

  const cancelJob = async (job: JobSummary): Promise<void> => {
    setCancelError("");
    try {
      await apiPost(`/jobs/${job.id}/cancel`, {});
      await queryClient.invalidateQueries({ queryKey: ["global-activity-jobs"] });
    } catch (error) {
      setCancelError(error instanceof Error ? error.message : "Cancel failed");
    }
  };

  const setJobRunState = async (job: JobSummary, action: "pause" | "resume"): Promise<void> => {
    setCancelError("");
    try {
      await apiPost(`/jobs/${job.id}/${action}`, {});
      await queryClient.invalidateQueries({ queryKey: ["global-activity-jobs"] });
    } catch (error) {
      setCancelError(error instanceof Error ? error.message : `${action} failed`);
    }
  };

  const retryJob = async (job: JobSummary): Promise<void> => {
    setCancelError("");
    try {
      await apiPost(`/jobs/${job.id}/retry`, {});
      await queryClient.invalidateQueries({ queryKey: ["global-activity-jobs"] });
    } catch (error) {
      setCancelError(error instanceof Error ? error.message : "Retry failed");
    }
  };

  const purgeJob = async (job: JobSummary): Promise<void> => {
    setCancelError("");
    try {
      await apiDelete(`/jobs/${job.id}?deleteOutputs=true`);
      if (selectedJobId === job.id) setSelectedJobId("");
      await queryClient.invalidateQueries({ queryKey: ["global-activity-jobs"] });
    } catch (error) {
      setCancelError(error instanceof Error ? error.message : "Stop and purge failed");
    }
  };

  const commandLabel = (commandId: string): string => {
    if (commandId === "run-full-real-training-v7") return "V7 Strategy Pipeline";
    if (commandId === "train-v8-deep") return "V8 Deep GPU Model";
    if (commandId === "evaluate-factor-library-v7") return "All-factor Evaluation";
    return commandId;
  };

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
    <section className={`vnext-operations-dock ${open ? "open" : "collapsed"}`} style={{ height: open ? `${size}px` : "32px" }} aria-label="Operations Dock">
      {open ? <div className="vnext-dock-resizer" onPointerDown={beginResize} role="separator" aria-orientation="horizontal" aria-label="调整 Operations Dock 高度" /> : null}
      <header>
        <div className="vnext-dock-tabs">
          {dockTabs.map(({ id, label, icon: Icon }) => (
            <button type="button" key={id} className={tab === id && open ? "active" : ""} onClick={() => setTab(id)}>
              <Icon size={14} /> {label}
              {id === "tasks" && activeCount ? <em>{activeCount}</em> : null}
              {id === "alerts" && alerts.length ? <em className="warning">{alerts.length}</em> : null}
            </button>
          ))}
        </div>
        <div className="vnext-dock-summary">
          <span>不会发出真实委托</span>
          <button type="button" onClick={toggle} aria-label={open ? "收起 Operations Dock" : "展开 Operations Dock"}>{open ? <CaretDown size={15} /> : <CaretUp size={15} />}</button>
        </div>
      </header>

      {open ? (
        <div className="vnext-dock-body">
          {tab === "tasks" ? (
            <div className="vnext-task-list">
              {jobs.length ? jobs.slice(0, 80).map((job) => (
                <div key={job.id} className={`vnext-task-row ${job.id === selectedJob?.id ? "active" : ""}`}>
                  <button type="button" className="vnext-task-main" onClick={() => setSelectedJobId(job.id)} onDoubleClick={() => openPath(`/training?job=${job.id}`)}>
                    <span className={`vnext-job-state state-${job.status}`} />
                    <span><strong>{commandLabel(job.commandId)}</strong><small>{job.commandId} · {job.id} · {formatDate(job.createdAt)}</small></span>
                    <em>{job.progress === null || job.progress === undefined ? "—" : `${Math.round(job.progress * 100)}%`}{job.stage ? ` · ${job.stage}` : ""}</em>
                    <b>{job.status}</b>
                  </button>
                  <div className="vnext-task-actions">
                    {job.status === "running" ? <button type="button" className="vnext-pause-job" onClick={() => void setJobRunState(job, "pause")}><Pause size={14} />暂停</button> : null}
                    {job.status === "paused" ? <button type="button" className="vnext-resume-job" onClick={() => void setJobRunState(job, "resume")}><Play size={14} />继续</button> : null}
                    {ACTIVE_STATUSES.includes(job.status) ? <button type="button" className="vnext-cancel-job" onClick={() => void cancelJob(job)}><XCircle size={14} />停止</button> : null}
                    {job.canRetry ? <button type="button" className="vnext-retry-job" onClick={() => void retryJob(job)}><ArrowClockwise size={14} />重试</button> : null}
                    <button type="button" className="vnext-purge-job" onClick={() => void purgeJob(job)}><XCircle size={14} />{ACTIVE_STATUSES.includes(job.status) ? "停止并清除" : "清除"}</button>
                  </div>
                </div>
              )) : <p className="vnext-dock-empty">没有任务记录。</p>}
              {cancelError ? <p className="vnext-dock-error">{cancelError}</p> : null}
            </div>
          ) : null}

          {tab === "logs" ? (
            <div className="vnext-log-viewer">
              <aside>{jobs.slice(0, 40).map((job) => <button type="button" key={job.id} className={job.id === selectedJob?.id ? "active" : ""} onClick={() => setSelectedJobId(job.id)}>{job.commandId}<small>{job.status}</small></button>)}</aside>
              <pre>{logs.data?.data.length ? logs.data.data.join("\n") : selectedJob ? "这个任务没有留下日志。" : "没有可以查看日志的任务。"}</pre>
            </div>
          ) : null}

          {tab === "alerts" ? (
            <div className="vnext-alert-list">
              {alerts.length ? alerts.map((alert) => <button type="button" key={alert.id} onClick={() => openPath(alert.path)}><WarningCircle size={16} /><span><strong>{alert.title}</strong><small>{alert.detail}</small></span></button>) : <p className="vnext-dock-empty">流水线正常，最近 7 天没有失败的任务。</p>}
            </div>
          ) : null}

          {tab === "events" ? (
            <div className="vnext-event-state"><Pulse size={26} /><span><strong>任务事件流</strong><small>状态：{realtime.status}</small><small>最近一条：{realtime.lastEventAt ?? "还没有收到"}</small></span></div>
          ) : null}

          {tab === "resources" ? (
            <div className="vnext-resource-grid">
              <span><small>CPU</small><strong>{resources.data?.data.cpuPercent == null ? "未知" : `${resources.data.data.cpuPercent.toFixed(0)}%`}</strong></span>
              <span><small>RAM</small><strong>{resources.data?.data.memoryPercent == null ? "未知" : `${resources.data.data.memoryPercent.toFixed(0)}%`}</strong></span>
              {(resources.data?.data.gpus ?? []).map((gpu) => (
                <span className="vnext-gpu-card" key={gpu.index}>
                  <small>GPU {gpu.index} · {gpu.name}</small>
                  <strong>{gpu.utilizationPercent == null ? "—" : `${gpu.utilizationPercent.toFixed(0)}%`}</strong>
                  <i aria-label={`GPU utilization ${gpu.utilizationPercent ?? 0}%`}><b style={{ width: `${Math.max(0, Math.min(100, gpu.utilizationPercent ?? 0))}%` }} /></i>
                  <em>
                    VRAM {gpu.memoryUsedMiB ?? "—"} / {gpu.memoryTotalMiB ?? "—"} MiB
                    {" · "}{gpu.temperatureC ?? "—"}°C
                    {" · "}{gpu.powerDrawW == null ? "—" : `${gpu.powerDrawW.toFixed(0)}W`}
                  </em>
                </span>
              ))}
              {!resources.data?.data.gpus.length ? <p>读不到 GPU 状态，需要 GPU 的训练会拒绝启动。</p> : null}
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
