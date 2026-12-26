import type { UseQueryResult } from "@tanstack/react-query";
import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import type { ApiResponse, StrategyDefaults, StrategyDraft, StrategyLaunchResult, StrategyValidation } from "../../api/types";
import { isCouncilV2 } from "../council/protocol";
import { PastDuration } from "../operations/PastDuration";
import { toRun } from "../research/chosen";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Fact } from "../workbench/parts";
import { allRight } from "../workbench/fields";
import { candidateCount, repairFor, type Draft } from "./draft";
import { t, tx } from "../../i18n";

/** Can this draft run, and if not, what stands in the way. The server decides; nothing here overrides it. */
export function LaunchPanel({ check, draft, defaults, approved, busy, error, launched, saved, onApprove, onChange, onSave, onLaunch }: {
  check: UseQueryResult<ApiResponse<StrategyValidation>, Error>;
  draft: Draft;
  defaults: StrategyDefaults | null | undefined;
  approved: boolean;
  busy: "save" | "launch" | null;
  error: string;
  launched: StrategyLaunchResult["run"] | null;
  saved: boolean;
  onApprove: (approved: boolean) => void;
  onChange: (change: Partial<StrategyDraft>) => void;
  onSave: () => void;
  onLaunch: () => void;
}): JSX.Element {
  const result = check.data?.data;
  // The previous answer stays visible while a changed draft is being checked, but it does not count.
  const current = !check.isFetching && !check.isPlaceholderData && !check.error;
  const contract = !result || isCouncilV2(result);
  const ready = Boolean(current && result?.valid && contract);
  const objections = result?.decisionCouncil.filter((role) => role.status === "blocked" && role.id !== "governance") ?? [];
  const blocking = result?.issues.filter((issue) => issue.severity === "blocking").length ?? 0;
  const headline = check.error ? t("检查没有完成") : !result ? t("正在检查") : ready ? t("可以启动") : result.valid && contract ? t("正在检查") : t("现在不能启动");
  return (
    <section className="atlas-surface" data-rail={ready ? "success" : result && (!result.valid || !contract) ? "danger" : undefined} aria-label={t("启动检查")} aria-busy={check.isFetching}>
      <header className="atlas-surface-header"><h2 aria-live="polite">{headline}</h2>{blocking ? <small>{t("{0} 个问题", blocking)}</small> : null}</header>
      <div className="atlas-surface-body">
        {check.error ? <TruthNotice tone="warning">{check.error.message}</TruthNotice> : null}
        {contract ? null : <TruthNotice tone="warning">{t("议事会协议和本页不一致，不能启动。请更新工作台后重试。")}</TruthNotice>}
        {result?.issues.length ? (
          <ul className="issue-list">
            {result.issues.map((issue) => {
              const repair = repairFor(issue, draft, defaults);
              return (
                <li key={`${issue.code}-${issue.title}`} data-severity={issue.severity}>
                  <strong>{issue.title}</strong>{issue.severity === "blocking" ? null : <> <span className="atlas-chip" data-tone="warning">{t("只是提醒")}</span></>}
                  <p>{issue.detail}</p>
                  {repair ? <button type="button" className="atlas-action" onClick={() => onChange(repair.change)}>{repair.label}</button> : null}
                </li>
              );
            })}
          </ul>
        ) : null}
        <dl className="atlas-facts">
          {result?.evaluation ? <Fact label={t("评估区间")}>{tx("{0} 至 {1}{2}", result.evaluation.start, result.evaluation.end, <small>{t("{0} 个交易日{1}", result.evaluation.days, result.evaluation.readsUntil ? t("，用到 {0} 的价格", result.evaluation.readsUntil) : "")}</small>)}</Fact> : null}
          <Fact label={t("候选组合")}>{tx("{0} 个{1}", candidateCount(draft), <small>{t("每个都计入试验次数")}</small>)}</Fact>
          <PastDuration
            command="run-full-real-training-v7"
            basis={draft.universeScope === "pilot" ? t("只算用同一种模型、跑一部分股票的运行。") : t("只算用同一种模型、跑全市场的运行。")}
            like={(parameters) => (parameters.model ?? "ridge") === draft.model && Boolean(parameters.symbols_file) === (draft.universeScope === "pilot")}
          />
          <Fact label="GPU">{draft.requireGpu ? t("需要。读不到 GPU 时会拒绝启动") : t("不需要")}</Fact>
          {objections.length ? <Fact label={t("反对的智能体")}>{objections.map((role) => <div key={role.id}>{t("{0}：{1}", role.label, role.finding)}</div>)}<small>{t("有一个反对就不能启动")}</small></Fact> : null}
        </dl>
        <label className="atlas-check">
          {tx("{0}我核对过以上内容，批准这一次研究运行", <input type="checkbox" checked={approved} disabled={!ready} onChange={(event) => onApprove(event.target.checked)} />)}</label>
        <p className="atlas-note">{t("改动任何一项都要重新批准。启动只做研究和纸面回测，不会下单。")}</p>
        <div className="atlas-row">
          <button type="button" className="atlas-action" data-variant="primary" disabled={!ready || !approved || busy !== null} onClick={(event) => { if (allRight(event.currentTarget)) onLaunch(); }}>{busy === "launch" ? t("正在启动") : t("启动")}</button>
          <button type="button" className="atlas-action" disabled={busy !== null} onClick={(event) => { if (allRight(event.currentTarget)) onSave(); }}>{busy === "save" ? t("正在保存") : t("保存")}</button>
        </div>
        <p className="atlas-note">{tx("启动后到{0}看进度，完成后结果也在那里。“回测”不列这类运行。", <Link to="/runs">{t("研究运行")}</Link>)}</p>
        {error ? <TruthNotice tone="warning">{error}</TruthNotice> : null}
        {saved ? <p role="status">{t("已保存为新版本。")}</p> : null}
        {launched ? <p role="status">{tx("运行已经开始。{0}", <Link className="ops-link" to={toRun(launched.runId)}>{tx("查看进度 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>)}</p> : null}
      </div>
    </section>
  );
}
