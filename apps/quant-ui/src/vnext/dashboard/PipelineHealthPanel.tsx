import { ArrowRight, CaretDown, CheckCircle, Question, WarningCircle, XCircle } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import type { Healthcheck, PipelineHealth } from "../../api/operations";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { PIPELINE, STAGE, type Tone } from "../operations/labels";
import { moduleForVNextPath } from "../workspace/modules";

const TONE_ICON = { success: CheckCircle, warning: WarningCircle, danger: XCircle, neutral: Question };

function StateIcon({ tone }: { tone: Tone }): JSX.Element {
  const Icon = TONE_ICON[tone];
  return <Icon size={16} weight="fill" aria-hidden="true" />;
}

function chinaMinute(iso: string | null | undefined): string | null {
  if (!iso) return null;
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? null
    : date.toLocaleString("zh-CN", { timeZone: "Asia/Shanghai", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}

/** "Since when, how many runs in a row" — the sentence nobody could read before. */
function outageLine(pipeline: PipelineHealth): string {
  const { outage, latestRun } = pipeline;
  if (!outage) return latestRun ? `最近一次运行 ${latestRun.runDate} 已完成。` : "没有任何运行记录。";
  const last = outage.lastCompletedRun ? `最后一次完成是 ${outage.lastCompletedRun}。` : "没有任何一次完成的记录。";
  const unread = outage.unreadableRuns ? `其中 ${outage.unreadableRuns} 份记录无法读取。` : "";
  return `自 ${outage.since} 起连续 ${outage.runs} 次运行没有完成，${last}${unread}`;
}

function HealthcheckFindings({ check }: { check: Healthcheck }): JSX.Element {
  const at = chinaMinute(check.generatedAt);
  if (check.status === "unknown") {
    return (
      <div>
        <h3>健康检查<span className="ops-state" data-tone="warning"><StateIcon tone="warning" />状态未知</span></h3>
        <p>{check.reason}{at ? `，最后一次是 ${at}` : ""}。没有这份记录，运行完成也不算正常。</p>
        <p><code>{check.sourcePath}</code></p>
      </div>
    );
  }
  if (!check.findings.length) return <div><h3>健康检查<small>{at}</small></h3><p>没有发现运行之外的问题。</p></div>;
  return (
    <div>
      <h3>健康检查还发现<small>{at}</small></h3>
      {check.findings.map((finding) => {
        const tone = finding.state === "failed" ? "danger" : "warning";
        return (
          <details key={finding.id}>
            <summary><span className="ops-state" data-tone={tone}><StateIcon tone={tone} />{finding.label}</span><small>{finding.state === "failed" ? "未通过" : "提醒"}，{finding.since} 起记录，{finding.days} 天</small><CaretDown size={12} aria-hidden="true" /></summary>
            <ul>{finding.details.map((detail) => <li key={detail.raw} title={detail.raw}>{detail.text}</li>)}</ul>
          </details>
        );
      })}
    </div>
  );
}

export function PipelineHealthPanel({ view }: { view: OperationsHealthView }): JSX.Element {
  const { label, tone } = PIPELINE[view.status];
  const pipeline = view.health?.pipeline;
  const recorded = chinaMinute(pipeline?.latestRun?.recordedAt);
  return (
    <section className="atlas-surface ops-pipeline" data-rail={tone === "neutral" ? undefined : tone} aria-labelledby="ops-pipeline-title" aria-busy={view.status === "loading"}>
      <header>
        <div>
          <span className="atlas-eyebrow">每日纸面流水线</span>
          <h2 id="ops-pipeline-title">
            <span className="ops-state" data-tone={tone}><StateIcon tone={tone} />{label}</span>
            {pipeline && pipeline.status !== "healthy" ? <span>{pipeline.reason}</span> : null}
          </h2>
          {pipeline ? <p>{outageLine(pipeline)}</p> : null}
          {view.status === "loading" ? <p role="status">正在读取运行记录。</p> : null}
          {view.error ? <p role="alert">读不到运行状态（{view.error}）。不要当作正常处理：先确认 API 在运行，再查看 runtime/paper/fresh_blind/health.json。</p> : null}
        </div>
        {view.error ? <button type="button" className="atlas-action" onClick={view.retry}>重新读取</button> : null}
      </header>

      {pipeline?.latestRun ? (
        <ol className="ops-stages" aria-label={`${pipeline.latestRun.runDate} 运行的各阶段`}>
          {pipeline.latestRun.stages.map((stage) => {
            const state = STAGE[stage.state];
            return <li key={stage.id} data-tone={state.tone} title={stage.raw ? `记录原文：${stage.raw}` : undefined}><StateIcon tone={state.tone} /><span><strong>{stage.label}</strong><small>{state.label}</small></span></li>;
          })}
        </ol>
      ) : null}

      {pipeline ? (
        <div className="ops-cause">
          {pipeline.cause ? (
            <div>
              <h3>当前原因<small>自 {pipeline.cause.since}，{pipeline.cause.runs} 次运行</small></h3>
              <p>{pipeline.cause.summary}</p>
              {pipeline.cause.blocking.length ? (
                <ul className="ops-blocking" aria-label="阻塞下单的股票">
                  {pipeline.cause.blocking.map((item) => <li key={item.symbol}><code>{item.symbol}</code><span>{item.reason ?? "没有记录原因"}{item.first ? `，${item.first}${item.last && item.last !== item.first ? ` 至 ${item.last}` : ""}` : ""}</span></li>)}
                </ul>
              ) : null}
            </div>
          ) : null}
          <HealthcheckFindings check={pipeline.healthcheck} />
        </div>
      ) : null}

      {pipeline ? (
        <footer>
          {pipeline.nextAction ? (
            <p><strong>下一步</strong>{pipeline.nextAction.text}{pipeline.nextAction.path ? <Link to={pipeline.nextAction.path}>打开{moduleForVNextPath(pipeline.nextAction.path).label} <ArrowRight size={12} aria-hidden="true" /></Link> : null}</p>
          ) : null}
          <small>{recorded ? `记录于 ${recorded}（北京时间） · ` : ""}{pipeline.sourcePath ? <code>{pipeline.sourcePath}</code> : "没有记录文件"} · 处理手册 <code>{pipeline.runbook}</code></small>
        </footer>
      ) : null}
    </section>
  );
}
