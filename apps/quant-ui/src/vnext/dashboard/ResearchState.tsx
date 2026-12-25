import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { useRegister, type QuestionStatus, type ResearchQuestion } from "../../api/register";
import type { BacktestSummary, ModelSummary, ResultStanding, StandingFields } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { STANDING, countByStanding } from "../research/standing";
import { QUESTION } from "../runs/ResearchQuestions";
import { GoalInterval } from "./GoalInterval";
import { DataTable } from "../workbench/DataTable";
import { gap, t, tx } from "../../i18n";

const ORDER: ResultStanding[] = ["passed", "unverified", "failed", "withdrawn"];

interface Artifacts { label: string; path: string; results?: StandingFields[]; error?: string }

/** How many results stand where. A list that could not be read has no numbers, not zeros. */
function Counts({ rows }: { rows: Artifacts[] }): JSX.Element {
  const counted = rows.map((row) => ({ ...row, counts: row.results ? countByStanding(row.results) : null }));
  return (
    <DataTable
      label={t("各结论的数量")} rows={counted} rowKey={({ path }) => path} cards={false}
      note={({ counts, error }) => (counts ? (counts.control ? t("不含 {0} 个对照组", counts.control) : null) : error ? t("读取失败：{0}", error) : t("读取中"))}
      columns={[
        { header: t("产物"), cell: ({ label, path }) => <Link to={path}>{label}</Link> },
        ...ORDER.map((standing) => ({
          header: STANDING[standing].label, numeric: true,
          cell: ({ counts }: (typeof counted)[number]) => (counts ? <span data-zero={counts[standing] === 0}>{counts[standing]}</span> : "—"),
        })),
      ]}
    />
  );
}

/** How many research questions stand where, in the order of their life. */
function countBy(questions: ResearchQuestion[]): Array<[QuestionStatus, number]> {
  return (Object.keys(QUESTION) as QuestionStatus[]).map((status): [QuestionStatus, number] => [status, questions.filter((question) => question.status === status).length]).filter(([, number]) => number > 0);
}

export function ResearchState(): JSX.Element {
  const backtests = useApi<BacktestSummary[]>(["backtests"], "/backtests");
  const models = useApi<ModelSummary[]>(["models"], "/models");
  const register = useRegister().data?.data;
  const goal = register?.goal;
  const measured = register?.questions?.find((question) => question.excess);
  const statuses = countBy(register?.questions ?? []);
  const runs = backtests.data?.data;
  const passed = runs?.filter((run) => run.standing === "passed").length;
  return (
    <section className="atlas-surface" aria-labelledby="research-state-title">
      <header className="atlas-surface-header"><h2 id="research-state-title">{t("研究结论")}</h2></header>
      <div className="ops-research">
        {goal ? <p><strong>{t("目标")}</strong> {goal.text}</p> : null}
        {goal && measured?.excess ? (
          <div>
            <h3>{t("最近一次登记过的收益检验：比等权组合每年多多少个百分点")}</h3>
            <GoalInterval excess={measured.excess} goal={goal.excessPoints} />
            <p>{measured.question}{gap}{measured.result} {measured.backtestId ? <Link className="ops-link" to={`/backtests?run=${measured.backtestId}`}>{tx("打开这次回测 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link> : null}</p>
          </div>
        ) : null}
        {statuses.length ? <ul className="ops-counts" aria-label={t("研究问题的状态")}>{statuses.map(([status, number]) => <li key={status}><strong>{number}</strong><span className="ops-state" data-tone={QUESTION[status].tone}>{QUESTION[status].label}</span></li>)}</ul> : null}
        <p>{runs === undefined ? t("正在读取回测结论。") : passed ? t("{0} 个回测通过了预先登记的检验。", passed) : t("没有策略通过预先登记的检验，目前没有可以上线的策略。")}</p>
        <Counts rows={[
          { label: t("回测"), path: "/backtests", results: runs, error: backtests.error?.message },
          { label: t("模型"), path: "/models", results: models.data?.data, error: models.error?.message },
        ]} />
        <Link className="ops-link" to="/runs">{tx("查看全部研究问题 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>
      </div>
    </section>
  );
}
