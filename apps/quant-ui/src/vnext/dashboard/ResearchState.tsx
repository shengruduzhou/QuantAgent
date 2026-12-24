import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { useRegister, type QuestionStatus, type ResearchQuestion } from "../../api/register";
import type { BacktestSummary, ModelSummary, Preregistration, ResultStanding, StandingFields } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { STANDING, countByStanding } from "../research/standing";
import { QUESTION } from "../runs/ResearchQuestions";
import { GoalInterval } from "./GoalInterval";
import { ScrollTable } from "../workbench/parts";
import { t, tx } from "../../i18n";

const ORDER: ResultStanding[] = ["passed", "unverified", "failed", "withdrawn"];

function Counts({ label, path, results, error }: { label: string; path: string; results?: StandingFields[]; error?: string }): JSX.Element {
  const counts = results ? countByStanding(results) : null;
  return (
    <tr>
      <th scope="row"><Link to={path}>{label}</Link></th>
      {counts ? ORDER.map((standing) => <td key={standing} className="num" data-zero={counts[standing] === 0}>{counts[standing]}</td>)
        : <td colSpan={ORDER.length}>{error ? t("读取失败：{0}", error) : t("读取中")}</td>}
    </tr>
  );
}

/** How many research questions stand where, in the order of their life. */
function countBy(questions: ResearchQuestion[]): Array<[QuestionStatus, number]> {
  return (Object.keys(QUESTION) as QuestionStatus[]).map((status): [QuestionStatus, number] => [status, questions.filter((question) => question.status === status).length]).filter(([, number]) => number > 0);
}

/** Pre-registered experiments behind the listed backtests, one row each. */
function experiments(backtests: BacktestSummary[]): Preregistration[] {
  const seen = new Map<string, Preregistration>();
  for (const { preregistration } of backtests) if (preregistration) seen.set(preregistration.sourcePath, preregistration);
  return [...seen.values()];
}

function verdictText({ verdict, criteria, inconclusive }: Preregistration): string {
  if (verdict !== "FAIL") return verdict === "PASS" ? t("通过。") : t("{0}。", verdict);
  const measured = criteria.find((criterion) => criterion.passed === false && criterion.measured);
  return t("未通过{0}。{1}", inconclusive ? t("，数据无法判定有没有超额") : "", measured ? t("{0}。", measured.measured) : "");
}

export function ResearchState(): JSX.Element {
  const backtests = useApi<BacktestSummary[]>(["backtests"], "/backtests");
  const models = useApi<ModelSummary[]>(["models"], "/models");
  const register = useRegister().data?.data;
  const goal = register?.goal;
  const measured = register?.questions?.find((question) => question.excess);
  const statuses = countBy(register?.questions ?? []);
  const runs = backtests.data?.data?.filter((run) => !run.isReference);
  const judged = experiments(runs ?? []);
  const passed = runs?.filter((run) => run.standing === "passed").length;
  return (
    <section className="atlas-surface" aria-labelledby="research-state-title">
      <header className="atlas-surface-header"><h2 id="research-state-title">{t("研究结论")}</h2></header>
      <div className="ops-research">
        {goal ? <p><strong>{t("目标")}</strong>{goal.text}</p> : null}
        {goal && measured?.excess ? (
          <div>
            <h3>{t("最近一次登记过的收益检验：比等权组合每年多多少个百分点")}</h3>
            <GoalInterval excess={measured.excess} goal={goal.excessPoints} />
            <p>{measured.question} {measured.result}</p>
          </div>
        ) : null}
        {statuses.length ? <ul className="ops-counts" aria-label={t("研究问题的状态")}>{statuses.map(([status, number]) => <li key={status}><strong>{number}</strong><span className="ops-state" data-tone={QUESTION[status].tone}>{QUESTION[status].label}</span></li>)}</ul> : null}
        <p>{runs === undefined ? t("正在读取回测结论。") : passed ? t("{0} 个回测通过了预先登记的检验。", passed) : t("没有策略通过预先登记的检验，目前没有可以上线的策略。")}</p>
        <ScrollTable label={t("各结论的数量")}>
          <thead><tr><th scope="col">{t("产物")}</th>{ORDER.map((standing) => <th scope="col" key={standing} className="num">{STANDING[standing].label}</th>)}</tr></thead>
          <tbody>
            <Counts label={t("回测")} path="/backtests" results={runs} error={backtests.error?.message} />
            <Counts label={t("模型")} path="/models" results={models.data?.data} error={models.error?.message} />
          </tbody>
        </ScrollTable>
        {measured ? null : judged.map((item) => (
          <p key={item.sourcePath}><strong>{item.experiment}</strong>{verdictText(item)}<code>{item.sourcePath}</code></p>
        ))}
        <Link className="ops-link" to="/runs">{tx("查看全部研究问题 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>
      </div>
    </section>
  );
}
