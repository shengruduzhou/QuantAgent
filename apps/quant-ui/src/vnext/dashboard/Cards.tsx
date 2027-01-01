import { CheckCircle, CircleNotch, Clock, MinusCircle, ShieldCheck, XCircle } from "@phosphor-icons/react";
import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { useMachineLoad, useSchedule, type ScheduledJob } from "../../api/dashboard";
import { useRegister } from "../../api/register";
import { describeReason } from "../../api/paperAccount";
import type { ApiResponse, CouncilRoster, ModelInputs } from "../../api/types";
import { commandName, isActive, jobLine, jobStatus } from "../../domain/jobs";
import { useApi } from "../../hooks/useApi";
import { useJobs } from "../../hooks/useJobs";
import { usePaperAccount } from "../../hooks/usePaperAccount";
import { gap, t } from "../../i18n";
import { formatBytes, formatNumber, formatPercent } from "../../utils/format";
import { vetoes } from "../council/Roster";
import { MODEL, programLine, tablesLine, testedLine, untilVerified, useModelResult } from "../factors/modelState";
import { BY_HAND, accountBlockers, killSwitchView, evidenceLine } from "../paper/accountState";
import { toRun } from "../research/chosen";
import { StandingChip } from "../research/standing";
import { Panel } from "./Panel";

const Waiting = ({ pending, error, what }: { pending: boolean; error: Error | null; what: string }): JSX.Element =>
  <p className="ops-body" role={error ? "alert" : "status"}>{pending ? t("正在读取。") : t("读不到{0}：{1}", what, error?.message ?? t("响应不完整"))}</p>;

const JOB_STATE: Record<ScheduledJob["state"], { label: string; tone: string; icon: ReactNode }> = {
  running: { label: t("运行中"), tone: "primary", icon: <CircleNotch size={14} className="spin" aria-hidden="true" /> },
  ran: { label: t("已运行"), tone: "neutral", icon: <CheckCircle size={14} aria-hidden="true" /> }, // that it started is no success
  starting: { label: t("正在启动"), tone: "neutral", icon: <Clock size={14} aria-hidden="true" /> },
  missed: { label: t("没有运行"), tone: "danger", icon: <XCircle size={14} weight="fill" aria-hidden="true" /> },
  useless: { label: t("不产生数据"), tone: "neutral", icon: <MinusCircle size={14} aria-hidden="true" /> },
};

const moment = (iso: string): string => iso.slice(5, 16).replace("T", " ");

/** What runs by itself on weekdays, and whether the last start left a trace. */
export function Schedule(): JSX.Element {
  const query = useSchedule();
  const jobs = query.data?.data;
  return (
    <Panel id="schedule" title={t("定时任务")} note={t("工作日，北京时间")}>
      {!jobs ? <Waiting pending={query.isPending} error={query.error} what={t("定时任务")} /> : (
        <ol className="ops-schedule">
          {jobs.map((job) => {
            const state = JOB_STATE[job.state];
            return (
              <li key={job.id} title={t("依据 {0}", job.tracePath)}>
                <time>{job.at}</time>
                <div><strong>{job.title}</strong><small>{job.purpose}</small>{job.state === "useless" ? <Link className="ops-link" to="/#decisions">{t("等你决定是否删除")}</Link> : null}</div>
                <span className="ops-state" data-tone={state.tone}>{state.icon}{state.label}{job.state === "useless" ? null : <><small>{t("上次写入 {0}", job.lastRunAt ? moment(job.lastRunAt) : t("从未"))}</small><small>{t("下次启动 {0}", moment(job.nextRunAt))}</small></>}</span>
              </li>
            );
          })}
        </ol>
      )}
      <p className="ops-foot">{t("“已运行”只说明启动过。结果看上面的流水线。")}</p>
    </Panel>
  );
}

export function PaperCard(): JSX.Element {
  const query = usePaperAccount();
  const account = query.isError ? undefined : query.data?.data;
  const risk = account?.riskState;
  const kill = killSwitchView(risk);
  const blockers = account && risk ? accountBlockers(account) : [];
  const evidence = account && evidenceLine(account);
  return (
    <Panel id="paper" title={t("纸面账户")} rail={risk && !blockers.length ? undefined : "warning"} link={["/paper", t("打开")]}>
      {!risk ? <Waiting pending={query.isPending} error={query.error} what={t("纸面账户")} /> : (
        <>
          <dl className="ops-figures" data-columns="2">
            <div><dt>{t("净值（元）")}</dt><dd>{risk.nav === null ? <span title={describeReason(risk.reasons.nav) ?? undefined}>{t("未测量")}</span> : formatNumber(risk.nav, 0)}</dd></div>
            <div><dt>{t("持仓")}</dt><dd>{t("{0} 只", Object.keys(account?.positions ?? {}).length)}</dd></div>
            <div><dt>{t("回撤 / 上限")}</dt><dd>{risk.drawdownFromPeak === null ? <span title={describeReason(risk.reasons.drawdownFromPeak) ?? undefined}>{t("未测量")}</span> : formatPercent(risk.drawdownFromPeak, 1)} / {risk.limits?.max_drawdown == null ? t("未配置") : formatPercent(risk.limits.max_drawdown, 0)}</dd></div>
            <div><dt>{t("风控")}</dt><dd><span className="ops-state" data-tone={kill.tone}>{kill.label}</span></dd></div>
          </dl>
          {blockers.map((blocker) => <p className="ops-body" key={blocker.text}>{blocker.text}</p>)}
          {evidence ? <p className="ops-body">{evidence}{account.progress.snapshotByHand ? <>{gap}<Link className="ops-link" to={`/paper#${BY_HAND}`}>{t("看要运行的命令")}</Link></> : null}</p> : null}
        </>
      )}
      <p className="ops-foot">{t("你在网页上下单的模拟账户，与盲测的候选组合无关。")}</p>
    </Panel>
  );
}

/** A row opens its run. Where none is registered there is no page to open, and the row says where the job is. */
export function RecentRuns(): JSX.Element {
  const query = useJobs();
  const jobs = query.isError ? undefined : query.data?.data;
  const shown = [...(jobs ?? [])].sort((a, b) => Number(isActive(b)) - Number(isActive(a)) || String(b.createdAt).localeCompare(String(a.createdAt))).slice(0, 5);
  return (
    <Panel id="jobs" title={t("最近的任务")} note={t("启动时间，北京时间")} link={["/runs", t("全部")]}>
      {!jobs ? <Waiting pending={query.isPending} error={query.error} what={t("任务列表")} /> : shown.length ? (
        <ul className="ops-list">
          {shown.map((job) => {
            const state = jobStatus(job.status);
            const name = job.labels?.strategyName;
            const row = (
              <>
                <div>
                  <strong>{name ?? commandName(job.commandId)}</strong>
                  <small>{jobLine(job)}</small>
                  {job.runId ? null : <small>{t("没有可以打开的页面，日志在底部的“任务”里")}</small>}
                </div>
                {job.standing === "withdrawn" ? <StandingChip result={{ standing: "withdrawn" }} /> : <span className="ops-state" data-tone={state.tone}>{state.label}</span>}
              </>
            );
            return <li key={job.id}>{job.runId ? <Link to={toRun(job.runId)}>{row}</Link> : row}</li>;
          })}
        </ul>
      ) : <p className="ops-body">{t("还没有任务。在策略实验室发起一次研究。")}</p>}
    </Panel>
  );
}

/** The independent agents that review every strategy before it may move on. */
export function CouncilCard(): JSX.Element {
  const query = useApi<CouncilRoster>(["council-roster"], "/council/roster");
  const roster = (query.data as ApiResponse<CouncilRoster> | undefined)?.data;
  return (
    <Panel id="council" title={t("决策议事会的智能体")} note={roster?.roles ? vetoes(roster.roles) : null} link={["/council", t("打开议事会")]}>
      {!roster?.roles ? <Waiting pending={query.isPending} error={query.error} what={t("决策议事会")} /> : (
        <ul className="ops-agents">
          {roster.roles.map((role) => <li key={role.id} title={role.veto ? t("可以否决：{0}", role.vetoScope) : undefined}><ShieldCheck size={15} aria-hidden="true" /><div><strong>{role.label}</strong><small>{role.domain}</small></div></li>)}
        </ul>
      )}
      <p className="ops-foot">{t("每个智能体按固定规则独立检查一个领域，并写出依据。缺少证据记为未知，不算通过。")}</p>
    </Panel>
  );
}

/** Without a reading there is no bar: an empty one is what 0 % looks like. */
function Meter({ label, share, text }: { label: string; share: number | null; text: string }): JSX.Element {
  const bar = share === null ? <i /> : (
    <i className="ops-meter" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(share * 100)} data-tone={share > 0.9 ? "warning" : undefined}><i style={{ width: `${share * 100}%` }} /></i>
  );
  return <li><span>{label}</span>{bar}<strong>{text}</strong></li>;
}

export function Machine(): JSX.Element {
  const query = useMachineLoad();
  const load = query.data?.data;
  const part = (value: number | null | undefined): number | null => (value == null ? null : value / 100);
  const text = (value: number | null | undefined): string => (value == null ? t("未知") : `${formatNumber(value, 0)}%`);
  return (
    <Panel id="machine" title={t("本机负载")}>
      {!load ? <Waiting pending={query.isPending} error={query.error} what={t("本机负载")} /> : (
        <ul className="ops-meters">
          <Meter label={t("处理器")} share={part(load.cpuPercent)} text={text(load.cpuPercent)} />
          <Meter label={t("内存")} share={part(load.memoryPercent)} text={text(load.memoryPercent)} />
          {(load.gpus ?? []).map((gpu) => <Meter key={gpu.index} label={t("显存")} share={gpu.memoryTotalMiB ? gpu.memoryUsedMiB / gpu.memoryTotalMiB : null} text={`${formatNumber(gpu.memoryUsedMiB / 1024, 1)} / ${formatNumber(gpu.memoryTotalMiB / 1024, 0)} GiB`} />)}
          <Meter label={t("磁盘")} share={load.diskFreeBytes != null && load.diskTotalBytes ? 1 - load.diskFreeBytes / load.diskTotalBytes : null} text={load.diskFreeBytes == null ? t("未知") : t("剩 {0}", formatBytes(load.diskFreeBytes))} />
        </ul>
      )}
    </Panel>
  );
}

/** The model that is being built from the published literature: how far it is, in three lines. */
export function HybridModel(): JSX.Element {
  const inputs = useApi<ModelInputs>(["model-inputs"], "/factors/model-inputs", undefined, untilVerified);
  const register = useRegister();
  const progress = inputs.data?.data?.progress;
  const status = register.data?.data.questions?.find(({ id }) => id === MODEL)?.status;
  const published = useModelResult().data?.data?.state === "published";
  return (
    <Panel id="model" title={t("混合模型")} link={["/factors?view=model", t("输入与结果")]}>
      {!progress ? <Waiting pending={inputs.isPending} error={inputs.error} what={t("混合模型")} /> : (
        <>
          <p className="ops-body">{tablesLine(progress)}</p>
          <p className="ops-body">{programLine(progress, status)}</p>
          <p className="ops-body">{register.isPending ? t("读研究登记中") : testedLine(status, published)}</p>
        </>
      )}
    </Panel>
  );
}
