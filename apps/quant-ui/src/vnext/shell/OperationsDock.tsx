import { useMemo, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { CaretDown, CaretUp, ChartBar, ListMagnifyingGlass, TerminalWindow, WarningCircle, type Icon } from "@phosphor-icons/react";
import { apiDelete } from "../../api/client";
import type { JobSummary, SystemResources } from "../../api/types";
import { commandName, isActive, jobProgress, jobStatus, recentFailures, refreshJobs } from "../../domain/jobs";
import { StandingChip } from "../research/standing";
import { useApi } from "../../hooks/useApi";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { chinaTime, formatDuration, formatNumber } from "../../utils/format";
import { JobControls } from "../operations/JobControls";
import { JobFailure } from "../operations/JobReport";
import { PIPELINE } from "../operations/labels";
import type { WorkspaceDockTab } from "../workspace/types";
import { t, tx } from "../../i18n";

const TABS: Array<{ id: WorkspaceDockTab; label: string; icon: Icon }> = [
  { id: "tasks", label: t("任务"), icon: ListMagnifyingGlass },
  { id: "logs", label: t("日志"), icon: TerminalWindow },
  { id: "alerts", label: t("告警"), icon: WarningCircle },
  { id: "resources", label: t("资源"), icon: ChartBar },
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

/** How the job ended, and that its result is void: the same words wherever a job is listed. */
const jobWords = (job: JobSummary, label = jobStatus(job.status).label): string => (job.standing === "withdrawn" ? t("{0}，结果已作废", label) : label);

function JobStatus({ job }: { job: JobSummary }): JSX.Element {
  const { label, tone } = jobStatus(job.status);
  return <span className="atlas-chip" data-tone={job.standing === "withdrawn" ? "danger" : tone}>{jobWords(job, label)}</span>;
}

function JobRow({ job, selected, select, openPath }: { job: JobSummary; selected: boolean; select: () => void; openPath: (path: string) => void }): JSX.Element {
  const queryClient = useQueryClient();
  const [removal, setRemoval] = useState<"" | "asked" | "kept">("");
  const [error, setError] = useState("");
  const remove = async (outputs: boolean): Promise<void> => {
    setError("");
    try {
      await apiDelete(`/jobs/${job.id}?deleteOutputs=${outputs}`);
      await refreshJobs(queryClient);
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : t("没有删除"));
    }
  };
  const [explained, setExplained] = useState(false);
  const active = isActive(job);
  const stage = job.stages?.at(-1)?.label ?? job.stage;
  // The chip already says "done" or "stopped"; what is left to add is a reason, or how long it took.
  const reason = ["succeeded", "cancelled"].includes(job.status) ? null : job.failure?.title ?? job.message;
  const took = job.elapsedSeconds == null ? null : t("用时 {0}", formatDuration(job.elapsedSeconds));
  return (
    <li className="dock-job" aria-current={selected || undefined}>
      <button type="button" className="dock-job-main" onClick={select}>
        <JobStatus job={job} />
        <span><strong>{commandName(job.commandId)}</strong>{job.labels?.strategyName ? ` ${job.labels.strategyName}` : ""}<small>{[chinaTime(job.createdAt), ...(active ? [stage, jobProgress(job)] : [reason, took])].filter(Boolean).join(" · ")}</small></span>
      </button>
      {/* Two keys, so that neither set of buttons takes over an element, and the focus, of the other. */}
      {removal === "asked" ? (
        <div key="confirm" className="dock-job-actions" role="group" aria-label={t("确认删除")}>
          <span>{tx("删除后不能恢复。{0}", job.canDeleteOutputs ? <>{tx("选“连文件一起删”会删掉 {0} 里的全部内容。", <code>{job.outputPaths.at(-1)}</code>)}</> : t("它写出的文件留在服务器上。"))}</span>
          <button type="button" className="atlas-action" data-variant={job.canDeleteOutputs ? undefined : "danger"} onClick={() => void remove(false)}>{t("只删记录")}</button>
          {job.canDeleteOutputs ? <button type="button" className="atlas-action" data-variant="danger" onClick={() => void remove(true)}>{t("连文件一起删")}</button> : null}
          <button type="button" className="atlas-action" autoFocus onClick={() => setRemoval("kept")}>{t("保留")}</button>
        </div>
      ) : (
        <div key="actions" className="dock-job-actions">
          <JobControls job={job} />
          {job.failure ? <button type="button" className="atlas-action" aria-expanded={explained} onClick={() => setExplained(!explained)}>{t("原因和日志")}</button> : null}
          {job.runId ? <button type="button" className="atlas-action" onClick={() => openPath(`/runs?run=${job.runId}`)}>{t("打开这次运行")}</button> : null}
          {active ? null : <button type="button" className="atlas-action" autoFocus={removal === "kept"} onClick={() => setRemoval("asked")}>{t("删除")}</button>}
        </div>
      )}
      {error ? <p className="job-note" role="alert">{error}</p> : null}
      {explained ? <JobFailure job={job} logOpen /> : null}
    </li>
  );
}

const share = (value: number | null | undefined): string => (value == null ? t("未知") : `${formatNumber(value, 0)}%`);

function Resources(): JSX.Element {
  const query = useApi<SystemResources>(["system-resources"], "/system/resources", undefined, { refetchInterval: 2_000 });
  const data = query.data?.data;
  return (
    <dl className="dock-resources">
      <div><dt>CPU</dt><dd>{share(data?.cpuPercent)}</dd></div>
      <div><dt>{t("内存")}</dt><dd>{share(data?.memoryPercent)}</dd></div>
      {(data?.gpus ?? []).map((gpu) => (
        <div key={gpu.index}>
          <dt>GPU {gpu.index} {gpu.name}</dt>
          <dd>{share(gpu.utilizationPercent)}<small>{t("显存 {0}{1}", gpu.memoryUsedMiB == null ? t("未知") : `${formatNumber(gpu.memoryUsedMiB, 0)} / ${formatNumber(gpu.memoryTotalMiB, 0)} MiB`, gpu.temperatureC == null ? "" : ` · ${gpu.temperatureC}°C`)}</small></dd>
        </div>
      ))}
      {data && !data.gpus.length ? <div><dt>GPU</dt><dd>{tx("读不到{0}", <small>{t("需要 GPU 的训练会拒绝启动")}</small>)}</dd></div> : null}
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
      title: t("每日流水线：{0}", PIPELINE[operations.status].label),
      detail: operations.error ?? [operations.health?.pipeline.reason, operations.health?.pipeline.todo].filter(Boolean).join(" · "),
      open: () => openPath("/"),
    }]),
    ...recentFailures(jobs).map((job) => ({
      id: job.id,
      title: t("{0}：{1}", commandName(job.commandId), job.failure?.title ?? t("任务失败")),
      detail: job.failure?.remediation ?? job.error ?? job.message ?? t("没有记录原因，请看日志。"),
      open: () => { setSelectedJobId(job.id); setTab("logs"); },
    })),
  ], [jobs, openPath, operations, setTab]);

  const beginResize = (event: React.PointerEvent<HTMLDivElement>): void => {
    event.currentTarget.setPointerCapture(event.pointerId);
    const move = (pointer: PointerEvent): void => setSize(window.innerHeight - pointer.clientY - 28);
    const over = ["pointerup", "pointercancel"] as const; // a finger can also be taken away
    const end = (): void => {
      window.removeEventListener("pointermove", move);
      over.forEach((type) => window.removeEventListener(type, end));
    };
    window.addEventListener("pointermove", move);
    over.forEach((type) => window.addEventListener(type, end));
  };

  return (
    <section className={`vnext-operations-dock ${open ? "open" : "collapsed"}`} style={{ height: open ? `${size}px` : "32px" }} aria-label={t("任务与告警")}>
      {open ? <div className="vnext-dock-resizer" onPointerDown={beginResize} role="separator" aria-orientation="horizontal" aria-label={t("拖动调整面板高度")} /> : null}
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
          <span>{open ? t("时间都是北京时间。不会发出真实委托。") : t("不会发出真实委托")}</span>
          <button type="button" onClick={toggle} aria-expanded={open} aria-label={open ? t("收起面板") : t("展开面板")}>{open ? <CaretDown size={15} /> : <CaretUp size={15} />}</button>
        </div>
      </header>

      {open ? (
        <div className="vnext-dock-body" tabIndex={0}>
          {tab === "tasks" ? (jobs.length
            ? <ul className="dock-list">{jobs.slice(0, 80).map((job) => <JobRow key={job.id} job={job} selected={job.id === selectedJob?.id} select={() => setSelectedJobId(job.id)} openPath={openPath} />)}</ul>
            : <p className="dock-empty">{t("没有任务记录。")}</p>) : null}

          {tab === "logs" ? (selectedJob ? (
            <div className="dock-logs">
              <ul>{jobs.slice(0, 40).map((job) => <li key={job.id}><button type="button" aria-pressed={job.id === selectedJob.id} onClick={() => setSelectedJobId(job.id)}>{commandName(job.commandId)}<small>{chinaTime(job.createdAt)} {jobWords(job)}</small></button></li>)}</ul>
              <pre tabIndex={0}>{logs.isPending ? t("正在读取日志。") : logs.error ? t("读不到日志：{0}", logs.error.message) : logs.data?.data.length ? logs.data.data.join("\n") : t("这个任务没有留下日志。")}</pre>
            </div>
          ) : <p className="dock-empty">{t("没有任务，所以没有日志。")}</p>) : null}

          {tab === "alerts" ? (alerts.length
            ? <ul className="dock-list">{alerts.map((alert) => <li key={alert.id}><button type="button" className="dock-alert" onClick={alert.open}><strong>{alert.title}</strong><small>{alert.detail}</small></button></li>)}</ul>
            : <p className="dock-empty">{t("流水线正常，最近 7 天没有失败的任务。")}</p>) : null}

          {tab === "resources" ? <Resources /> : null}
        </div>
      ) : null}
    </section>
  );
}
