import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { goalFor, latestMeasured, useRegister, type QuestionStatus, type ResearchQuestion } from "../../api/register";
import type { BacktestSummary, IndexState, ModelSummary, ResultStanding, StandingFields } from "../../api/types";
import { untilIndexed, useApi } from "../../hooks/useApi";
import { STANDING, countByStanding, unfinished } from "../research/standing";
import { Limits, NOTHING_TO_DO, QUESTION, expectedBy } from "../runs/ResearchQuestions";
import { doNotQuoteAlone } from "../factors/judged";
import { MODEL, useModelResult } from "../factors/modelState";
import { GoalInterval, goalSentence } from "./GoalInterval";
import { DataTable } from "../workbench/DataTable";
import { gap, t, tx } from "../../i18n";

const ORDER: ResultStanding[] = ["passed", "effective", "unverified", "failed", "withdrawn"];

interface Artifacts { label: string; path: string; results?: StandingFields[]; error?: string; index?: Partial<IndexState> }

/** How many results stand where. A list that could not be read has no numbers, not zeros. */
function Counts({ rows }: { rows: Artifacts[] }): JSX.Element {
  const counted = rows.map((row) => ({ ...row, counts: row.results ? countByStanding(row.results) : null }));
  return (
    <DataTable
      label={t("各结论的数量")} rows={counted} rowKey={({ path }) => path}
      note={({ counts, error, index }) => (counts ? [counts.control ? t("不含 {0} 个对照组", counts.control) : "", unfinished(index)].filter(Boolean).join(" · ") : error ? t("读取失败：{0}", error) : t("读取中"))}
      columns={[
        { header: t("产物"), cell: ({ label, path }) => <Link to={path}>{label}</Link> },
        ...ORDER.filter((standing) => standing !== "effective" || counted.some(({ counts }) => counts?.effective)).map((standing) => ({
          header: STANDING[standing].label, numeric: true,
          cell: ({ counts }: (typeof counted)[number]) => (counts ? <span data-zero={counts[standing] === 0}>{counts[standing]}</span> : "—"),
        })),
      ]}
    />
  );
}

/** How many questions of one kind stand where, in the order of their life. */
function Questions({ title, questions }: { title: string; questions: ResearchQuestion[] }): JSX.Element | null {
  const counts = (Object.keys(QUESTION) as QuestionStatus[]).map((status) => [status, questions.filter((question) => question.status === status).length] as const).filter(([, number]) => number > 0);
  return counts.length ? (
    <div>
      <h3>{title}</h3>
      <ul className="ops-counts" aria-label={title}>{counts.map(([status, number]) => <li key={status}><strong>{number}</strong><span className="ops-state" data-tone={QUESTION[status].tone}>{QUESTION[status].label}</span></li>)}</ul>
    </div>
  ) : null;
}

export function ResearchState(): JSX.Element {
  const backtests = useApi<BacktestSummary[]>(["backtests"], "/backtests", undefined, untilIndexed);
  const models = useApi<ModelSummary[]>(["models"], "/models");
  const register = useRegister().data?.data;
  const goal = register?.goal;
  const measured = latestMeasured(register);
  const aimed = goalFor(register, measured);
  const hybrid = useModelResult().data?.data;
  const warning = measured?.id === MODEL && hybrid?.state === "published" ? doNotQuoteAlone(hybrid) : null;
  const questions = register?.questions ?? [];
  const runs = backtests.data?.data;
  const edges = questions.filter(({ kind }) => kind === "edge");
  const going = edges.filter(({ status, expected }) => status === "running" || expected);
  return (
    <section className="atlas-surface" aria-labelledby="research-state-title">
      <header className="atlas-surface-header"><h2 id="research-state-title">{t("研究结论")}</h2></header>
      <div className="ops-research">
        {goal ? <p><strong>{t("目标")}</strong> {goal.text}</p> : null}
        {goal && measured?.excess ? (
          <div>
            <h3>{t("最近一次登记过的收益检验：比等权组合每年多多少个百分点")}</h3>
            <GoalInterval excess={measured.excess} />
            {aimed === null ? null : <p>{goalSentence(aimed)}</p>}
            {warning ? <p><strong>{warning}</strong></p> : null}
            {measured.comparison === goal.comparison ? null : <p>{t("这次的对照：{0}。目标的对照：{1}。所以两个数字不能直接相比。", measured.comparison, goal.comparison)}</p>}
            <p>{measured.question}{gap}{measured.result}</p>
            <Limits limits={measured.limits} />
            <p>{measured.backtestId ? <Link className="ops-link" to={`/backtests?run=${measured.backtestId}`}>{tx("打开这次回测 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link> : null}</p>
          </div>
        ) : null}
        {going.length ? (
          <div>
            <h3>{t("正在做的收益检验")}</h3>
            <ul className="reason-list">{going.map(({ id, question, expected, status }) => <li key={id}>{question} <strong>{[QUESTION[status].label, expected ? expectedBy(expected) : ""].filter(Boolean).map((part) => t("{0}。", part)).join(gap)}</strong>{status === "running" ? <small>{NOTHING_TO_DO}</small> : null}</li>)}</ul>
            {going.some(({ status }) => status === "running") ? <p>{t("检验程序在工作台以外运行，这里看不到进度。")}</p> : null}
          </div>
        ) : null}
        <Questions title={t("收益检验：能不能比等权组合多赚")} questions={edges} />
        {edges.length ? <p>{edges.some(({ status }) => status === "passed") ? t("通过收益检验只表示可以进入纸面跟踪和下一关检查。目前没有可以上线的策略。") : t("没有策略通过预先登记的检验，目前没有可以上线的策略。")}</p> : null}
        <Questions title={t("数据和工程检验：通过不代表赚钱")} questions={questions.filter(({ kind }) => kind === "engineering")} />
        <Counts rows={[
          { label: t("回测"), path: "/backtests", results: runs, error: backtests.error?.message, index: backtests.data?.provenance },
          { label: t("模型"), path: "/models", results: models.data?.data, error: models.error?.message },
        ]} />
        <Link className="ops-link" to="/runs">{tx("查看全部研究问题 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>
      </div>
    </section>
  );
}
