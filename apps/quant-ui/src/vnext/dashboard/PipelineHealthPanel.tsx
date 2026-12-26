import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { useSchedule } from "../../api/dashboard";
import { useRegister } from "../../api/register";
import { usePaperAccount } from "../../hooks/usePaperAccount";
import type { Healthcheck, PipelineHealth } from "../../api/operations";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { gap, t, tx } from "../../i18n";
import { chinaTime, chinaToday } from "../../utils/format";
import { Asked, Findings, NamesLink, Todo, countsStocks, sinceLine } from "../operations/Finding";
import { PIPELINE, STAGE } from "../operations/labels";
import { StateIcon } from "../operations/StateIcon";
import { BY_HAND, evidenceDue, evidenceLine } from "../paper/accountState";
import { Path } from "../workbench/parts";
import { moduleForVNextPath } from "../workspace/modules";
import { answerBy } from "./OwnerPanels";

function runLine({ outage, latestRun }: PipelineHealth): string {
  if (!latestRun) return t("没有任何运行记录。");
  const recorded = chinaTime(latestRun.recordedAt) ?? t("时间未知");
  const latest = t("最近一次运行是 {0}，{1} 记录。", latestRun.runDate, recorded.startsWith(latestRun.runDate) ? recorded.slice(11) : recorded);
  if (!outage) return latest;
  const length = outage.sessions === null ? t("从 {0} 起没有一次全部完成。", outage.since) : t("从 {0} 起 {1} 个交易日没有一次全部完成。", outage.since, outage.sessions);
  const last = outage.lastCompletedRun ? t("最后一次全部完成是 {0}。", outage.lastCompletedRun) : t("没有任何一次全部完成的记录。");
  return [latest, length, last, outage.unreadableRuns ? t("其中 {0} 份记录无法读取。", outage.unreadableRuns) : ""].filter(Boolean).join(" ");
}

/** "共 12 项检查：1 项失败，1 项提醒，10 项通过": every check with what became of it. */
function counted({ checks, findings, passed, runAgainSince }: Healthcheck): string {
  const failed = findings.filter(({ state }) => state === "failed").length;
  const warned = findings.length - failed;
  return t("共 {0} 项检查：{1}", checks, [
    failed ? t("{0} 项失败", failed) : "", warned ? t("{0} 项提醒", warned) : "",
    runAgainSince.length ? t("{0} 项等下次检查", runAgainSince.length) : "", passed.length ? t("{0} 项通过", passed.length) : "",
  ].filter(Boolean).join(t("，")));
}

/** The two jobs whose result this panel shows, in the order they start. */
function NextRuns(): JSX.Element | null {
  const jobs = useSchedule().data?.data;
  const names: Record<string, string> = { price_update: t("行情补数"), blind_test: t("打分记账") };
  const runs = (jobs ?? []).filter((job) => names[job.id]).sort((a, b) => a.nextRunAt.localeCompare(b.nextRunAt))
    .map((job) => `${job.nextRunAt.startsWith(chinaToday()) ? t("今天") : job.nextRunAt.slice(5, 10)} ${job.nextRunAt.slice(11, 16)} ${names[job.id]}`);
  return runs.length ? <small>{t("接下来自动运行：{0}（北京时间）。", runs.join(t("，")))}</small> : null;
}

/** What a trading evening asks of the reader while stocks are held: a session missed cannot be made up. */
function HeldStocks(): JSX.Element | null {
  const { data, isError } = usePaperAccount();
  const account = isError ? undefined : data?.data;
  const due = account && evidenceDue(account);
  return account && due?.tone ? <p><strong>{t("纸面账户：{0}。", due.words)}</strong>{gap}{evidenceLine(account)}{gap}<Link className="ops-link" to={`/paper#${BY_HAND}`}>{t("看要运行的命令")}</Link></p> : null;
}

/** What only the reader can do while something is wrong: how many answers are missing, and the first day one is needed by. */
function OwnersPart({ show }: { show: (panel: string) => void }): JSX.Element | null {
  const open = useRegister().data?.data.decisions?.open;
  if (!open?.length) return null;
  const first = open[0].neededBy; // the first of the list is the first one due
  return (
    <p>
      {!first ? t("等你决定的有 {0} 件。", open.length) : answerBy(first).tone === "danger" ? t("等你决定的有 {0} 件，最早一件的期限 {1} 已经过了。", open.length, first)
        : t("等你决定的有 {0} 件，最早一件最迟 {1} 答复。", open.length, first)}{gap}
      <Link className="ops-link" to="/#decisions" onClick={() => show("decisions")}>{t("看要决定什么")}</Link>
    </p>
  );
}

/** `show` brings back a panel the reader has hidden. */
export function PipelineHealthPanel({ view, show }: { view: OperationsHealthView; show: (panel: string) => void }): JSX.Element {
  const { label, tone } = PIPELINE[view.status];
  const pipeline = view.health?.pipeline;
  const { cause = null, healthcheck: check, latestRun } = pipeline ?? {};
  const checkedAt = chinaTime(check?.generatedAt);
  const known = check && check.status !== "unknown" ? check.findings : [];
  const failed = known.filter(({ state }) => state === "failed");
  const reminders = known.filter(({ state, todo }) => state === "warning" && todo !== pipeline?.todo);
  return (
    <section className="atlas-surface ops-pipeline" data-rail={tone === "neutral" ? undefined : tone} aria-labelledby="ops-pipeline-title" aria-busy={view.status === "loading"}>
      <header>
        <div>
          <h2 id="ops-pipeline-title">
            <small>{t("每日流水线")}</small>
            <span className="ops-state" data-tone={tone}><StateIcon tone={tone} />{label}</span>
            {pipeline && pipeline.status !== "healthy" ? <span>{pipeline.reason}</span> : null}
          </h2>
          {cause ? <p>{cause.summary}</p> : failed.length ? (
            <ul className="ops-reasons" aria-label={t("没有通过的原因")}>
              {failed.flatMap((finding) => finding.details.map((detail) => <li key={`${finding.id} ${detail.text}`} title={detail.raw}>{failed.length > 1 ? t("{0}：{1}", finding.label, detail.text) : detail.text}</li>))}
            </ul>
          ) : null}
          {!cause && failed.some(countsStocks) ? <p><NamesLink /></p> : null}
          {view.status === "loading" ? <p role="status">{t("正在读取运行记录。")}</p> : null}
          {view.error ? <p role="alert">{t("读不到运行状态（{0}）。不要当作正常处理：先确认 API 在运行，再查看 runtime/paper/fresh_blind/health.json。", view.error)}</p> : null}
        </div>
        {view.error ? <button type="button" className="atlas-action" onClick={view.retry}>{t("重新读取")}</button> : null}
      </header>

      {pipeline ? <div className="ops-todo"><HeldStocks /><Todo text={pipeline.todo} />{cause ? null : failed.map((finding) => <Asked key={finding.id} finding={finding} show={show} />)}{reminders.map(({ id, label, todo }) => <p key={id}>{t("提醒：{0}。{1}", label, todo)}</p>)}{pipeline.status === "healthy" ? null : <OwnersPart show={show} />}<p><small>{runLine(pipeline)}</small>{gap}<NextRuns /></p></div> : null}

      {latestRun ? (
        <ol className="ops-stages" aria-label={t("{0} 运行的各阶段", latestRun.runDate)}>
          {latestRun.stages.map((stage) => {
            const state = STAGE[stage.state];
            return <li key={stage.id} data-tone={state.tone} title={stage.raw ? t("记录原文：{0}", stage.raw) : undefined}><StateIcon tone={state.tone} /><span><strong>{stage.label}</strong><small>{state.label}</small></span></li>;
          })}
        </ol>
      ) : null}

      {pipeline && check ? (
        <details className="ops-detail">
          <summary>{cause ? t("原因、步骤和健康检查") : t("健康检查的全部结果")}</summary>
          <div className="ops-cause">
            {cause ? (
              <>
                <div>
                  <h3>{tx("当前原因{0}", <small>{sinceLine(cause)}</small>)}</h3>
                  <p>{cause.summary}</p>
                  {cause.code === "unclassified" ? <p><code>{cause.detail}</code></p> : null}
                  {cause.blocking.length ? (
                    <ul className="ops-blocking" aria-label={t("阻塞下单的股票")}>
                      {cause.blocking.map((item) => <li key={item.symbol}><code>{item.symbol}</code><span>{item.reason ?? t("没有记录原因")}{item.first ? t("，{0}{1}", item.first, item.last && item.last !== item.first ? t(" 至 {0}", item.last) : "") : ""}</span></li>)}
                    </ul>
                  ) : null}
                </div>
                <div>
                  <h3>{t("下一步")}</h3>
                  <p>{cause.action}{cause.path ? <Link className="ops-link" to={cause.path}>{tx("打开{0} {1}", moduleForVNextPath(cause.path).label, <ArrowRight size={12} aria-hidden="true" />)}</Link> : null}</p>
                </div>
              </>
            ) : null}
            <div className="ops-findings">
              <h3>{tx("健康检查{0}", <small>{[checkedAt ?? t("没有时间记录"), check.status === "unknown" ? "" : counted(check)].filter(Boolean).join(t("，"))}</small>)}</h3>
              {check.status === "unknown" ? <p>{t("{0}。没有这份记录，运行完成也不算正常。", check.reason)}</p>
                : check.findings.length ? <Findings findings={check.findings} />
                  : <p>{t("没有发现运行之外的问题。")}</p>}
              {check.status === "unknown" ? null : (
                <>
                  {check.statedAbove.length ? <p>{t("“{0}”也没有通过。说的是上面已经写出的问题，不另算一项。", check.statedAbove.join(t("、")))}</p> : null}
                  {check.runAgainSince.length ? <p>{t("{0} 项在上次检查时没有通过，之后又运行过，等下次检查再下结论：{1}。", check.runAgainSince.length, check.runAgainSince.join(t("、")))}</p> : null}
                  {check.passed.length ? <p>{t("{0} 项通过：{1}。", check.passed.length, check.passed.join(t("、")))}</p> : null}
                </>
              )}
            </div>
          </div>
          <footer>
            <small>{tx("时间都是北京时间。运行记录 {0}，健康检查 {1}，处理手册 {2}", pipeline.sourcePath ? <Path>{pipeline.sourcePath}</Path> : t("没有记录文件"), <Path>{check.sourcePath}</Path>, <Path>{pipeline.runbook}</Path>)}</small>
          </footer>
        </details>
      ) : null}
    </section>
  );
}
