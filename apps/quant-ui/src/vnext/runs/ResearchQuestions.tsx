import { Link, useSearchParams } from "react-router-dom";
import { useRegister, type QuestionStatus } from "../../api/register";
import type { Tone } from "../operations/labels";
import { INCONCLUSIVE, STANDING } from "../research/standing";
import { DataTable } from "../workbench/DataTable";
import { Path } from "../workbench/parts";
import { t } from "../../i18n";
import { chinaToday } from "../../utils/format";

export const QUESTION: Record<QuestionStatus, { label: string; tone: Tone }> = {
  preparing: { label: t("准备中"), tone: "neutral" },
  registered: { label: t("已登记，未运行"), tone: "neutral" },
  running: { label: t("进行中"), tone: "neutral" },
  passed: { label: t("通过"), tone: "success" },
  effective: { label: STANDING.effective.label, tone: "warning" },
  failed: { label: t("未通过"), tone: "danger" },
  inconclusive: INCONCLUSIVE,
  blocked: { label: t("没有跑成"), tone: "warning" },
};

/** When a verdict is expected, or that the day has passed without one. */
export const expectedBy = (day: string): string => (chinaToday() > day ? t("原定 {0} 有结论，还没有", day) : t("预计 {0} 有结论", day));

/** What a study that is running asks of the reader. */
export const NOTHING_TO_DO = t("不用你做什么，结果出来后会写在这里。");

/** What holds a result back, one by one. */
export function Limits({ limits }: { limits: string[] | undefined }): JSX.Element | null {
  return limits?.length ? <ul className="reason-list" aria-label={t("限制")}>{limits.map((limit) => <li key={limit}>{limit}</li>)}</ul> : null;
}

/** Every question registered before it was tested, with its answer: failures stay listed. */
export function ResearchQuestions(): JSX.Element {
  const register = useRegister();
  const questions = register.data?.data.questions;
  const [search] = useSearchParams();
  return (
    <section id="questions" className="atlas-surface" aria-labelledby="questions-title">
      <header className="atlas-surface-header"><h2 id="questions-title">{t("研究问题")}</h2><small>{t("先登记标准，再看结果")}</small></header>
      {questions?.length ? (
        <DataTable
          label={t("研究问题")} rows={questions} rowKey={({ id }) => id} selected={search.get("question") ?? undefined}
          note={({ kind, id }) => <>{kind === "edge" ? t("收益") : t("工程")} <code>{id}</code></>}
          columns={[
            { header: t("问题"), cell: ({ id, backtestId, question }) => <span id={id}>{backtestId ? <Link to={`/backtests?run=${backtestId}`}>{question}</Link> : question}</span> },
            { header: t("状态"), short: true, cell: ({ status, expected }) => <><span className="atlas-chip" data-tone={QUESTION[status].tone}>{QUESTION[status].label}</span>{expected ? <small>{expectedBy(expected)}</small> : null}</> },
            { header: t("结果"), cell: ({ status, result, limits, registration, source }) => { const written = registration ?? source; return <>{result ?? t("还没有结果")}{limits?.length ? <details><summary>{t("{0} 条限制", limits.length)}</summary><Limits limits={limits} /></details> : null}{status === "running" ? <small>{NOTHING_TO_DO}</small> : null}{written ? <small><Path>{written}</Path></small> : null}</>; } },
          ]}
        />
      ) : <p className="atlas-surface-body">{register.isPending ? t("正在读取。") : t("读不到研究登记。")}</p>}
    </section>
  );
}
