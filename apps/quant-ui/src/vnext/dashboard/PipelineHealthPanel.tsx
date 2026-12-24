import { ArrowRight, CaretDown, CheckCircle, Question, WarningCircle, XCircle } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { useSchedule } from "../../api/dashboard";
import type { Healthcheck, PipelineHealth } from "../../api/operations";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { chinaTime } from "../../utils/format";
import { PIPELINE, STAGE, type Tone } from "../operations/labels";
import { moduleForVNextPath } from "../workspace/modules";
import { t, tx } from "../../i18n";

const TONE_ICON = { success: CheckCircle, warning: WarningCircle, danger: XCircle, neutral: Question };

function StateIcon({ tone }: { tone: Tone }): JSX.Element {
  const Icon = TONE_ICON[tone];
  return <Icon size={16} weight="fill" aria-hidden="true" />;
}

/** "Since when, how many runs in a row" — the sentence nobody could read before. */
function outageLine(pipeline: PipelineHealth): string {
  const { outage, latestRun } = pipeline;
  if (!outage) return latestRun ? t("最近一次运行 {0} 已完成。", latestRun.runDate) : t("没有任何运行记录。");
  const last = outage.lastCompletedRun ? t("最后一次全部完成是 {0}。", outage.lastCompletedRun) : t("没有任何一次全部完成的记录。");
  const unread = outage.unreadableRuns ? t("其中 {0} 份记录无法读取。", outage.unreadableRuns) : "";
  return t("自 {0} 起连续 {1} 次运行没有全部完成，{2}{3}", outage.since, outage.runs, last, unread);
}

function HealthcheckFindings({ check }: { check: Healthcheck }): JSX.Element {
  const at = chinaTime(check.generatedAt);
  if (check.status === "unknown") {
    return (
      <div>
        <h3>{tx("健康检查{0}", <span className="ops-state" data-tone="warning">{tx("{0}状态未知", <StateIcon tone="warning" />)}</span>)}</h3>
        <p>{t("{0}{1}。没有这份记录，运行完成也不算正常。", check.reason, at ? t("，最后一次是 {0}", at) : "")}</p>
        <p><code>{check.sourcePath}</code></p>
      </div>
    );
  }
  if (!check.findings.length) return <div><h3>{tx("健康检查{0}", <small>{at}</small>)}</h3><p>{t("没有发现运行之外的问题。")}</p></div>;
  return (
    <div className="ops-findings">
      <h3>{tx("健康检查还发现{0}", <small>{at}</small>)}</h3>
      {check.findings.map((finding) => {
        const tone = finding.state === "failed" ? "danger" : "warning";
        return (
          <details key={finding.id}>
            <summary><span className="ops-state" data-tone={tone}><StateIcon tone={tone} />{finding.label}</span><small>{t("{0}，{1} 起记录，{2} 天", finding.state === "failed" ? t("未通过") : t("提醒"), finding.since, finding.days)}</small><CaretDown size={12} aria-hidden="true" /></summary>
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
  const recorded = chinaTime(pipeline?.latestRun?.recordedAt);
  const next = useSchedule().data?.data?.find((job) => job.id === "price_update")?.nextRunAt;
  return (
    <section className="atlas-surface ops-pipeline" data-rail={tone === "neutral" ? undefined : tone} aria-labelledby="ops-pipeline-title" aria-busy={view.status === "loading"}>
      <header>
        <div>
          <h2 id="ops-pipeline-title">
            <small>{t("每日流水线")}</small>
            <span className="ops-state" data-tone={tone}><StateIcon tone={tone} />{label}</span>
            {pipeline && pipeline.status !== "healthy" ? <span>{pipeline.reason}</span> : null}
          </h2>
          {pipeline?.cause ? <p>{pipeline.cause.summary} <strong>{pipeline.cause.todo}</strong></p> : null}
          {pipeline ? <p><small>{outageLine(pipeline)}</small> {next ? <small>{t("下一次自动更新 {0}。", next.slice(5, 16).replace("T", " "))}</small> : null}</p> : null}
          {view.status === "loading" ? <p role="status">{t("正在读取运行记录。")}</p> : null}
          {view.error ? <p role="alert">{t("读不到运行状态（{0}）。不要当作正常处理：先确认 API 在运行，再查看 runtime/paper/fresh_blind/health.json。", view.error)}</p> : null}
        </div>
        {view.error ? <button type="button" className="atlas-action" onClick={view.retry}>{t("重新读取")}</button> : null}
      </header>

      {pipeline?.latestRun ? (
        <ol className="ops-stages" aria-label={t("{0} 运行的各阶段", pipeline.latestRun.runDate)}>
          {pipeline.latestRun.stages.map((stage) => {
            const state = STAGE[stage.state];
            return <li key={stage.id} data-tone={state.tone} title={stage.raw ? t("记录原文：{0}", stage.raw) : undefined}><StateIcon tone={state.tone} /><span><strong>{stage.label}</strong><small>{state.label}</small></span></li>;
          })}
        </ol>
      ) : null}

      {pipeline ? (
        <details className="ops-detail">
          <summary>{t("原因、步骤和健康检查")}</summary>
          <div className="ops-cause">
            {pipeline.cause ? (
              <div>
                <h3>{tx("当前原因{0}", <small>{t("自 {0}，{1} 次运行", pipeline.cause.since, pipeline.cause.runs)}</small>)}</h3>
                <p>{pipeline.cause.summary}</p>
                {pipeline.cause.code === "unclassified" ? <p><code>{pipeline.cause.detail}</code></p> : null}
                {pipeline.cause.blocking.length ? (
                  <ul className="ops-blocking" aria-label={t("阻塞下单的股票")}>
                    {pipeline.cause.blocking.map((item) => <li key={item.symbol}><code>{item.symbol}</code><span>{item.reason ?? t("没有记录原因")}{item.first ? t("，{0}{1}", item.first, item.last && item.last !== item.first ? t(" 至 {0}", item.last) : "") : ""}</span></li>)}
                  </ul>
                ) : null}
              </div>
            ) : null}
            {pipeline.nextAction ? (
              <div>
                <h3>{t("下一步")}</h3>
                <p>{pipeline.nextAction.text}{pipeline.nextAction.path ? <Link className="ops-link" to={pipeline.nextAction.path}>{tx("打开{0} {1}", moduleForVNextPath(pipeline.nextAction.path).label, <ArrowRight size={12} aria-hidden="true" />)}</Link> : null}</p>
              </div>
            ) : null}
            <HealthcheckFindings check={pipeline.healthcheck} />
          </div>
          <footer>
            <small>{tx("{0}{1} · 处理手册 {2}", recorded ? t("记录于 {0}（北京时间） · ", recorded) : "", pipeline.sourcePath ? <code>{pipeline.sourcePath}</code> : t("没有记录文件"), <code>{pipeline.runbook}</code>)}</small>
          </footer>
        </details>
      ) : null}
    </section>
  );
}
