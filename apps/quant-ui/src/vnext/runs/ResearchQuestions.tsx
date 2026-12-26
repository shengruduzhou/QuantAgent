import { Link } from "react-router-dom";
import { useRegister, type QuestionStatus } from "../../api/register";
import type { Tone } from "../operations/labels";
import { INCONCLUSIVE, STANDING } from "../research/standing";
import { DataTable } from "../workbench/DataTable";
import { Path } from "../workbench/parts";
import { t } from "../../i18n";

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

/** Every question registered before it was tested, with its answer: failures stay listed. */
export function ResearchQuestions(): JSX.Element {
  const register = useRegister();
  const questions = register.data?.data.questions;
  return (
    <section className="atlas-surface" aria-labelledby="questions-title">
      <header className="atlas-surface-header"><h2 id="questions-title">{t("研究问题")}</h2><small>{t("先登记标准，再看结果")}</small></header>
      {questions?.length ? (
        <DataTable
          label={t("研究问题")} rows={questions} rowKey={({ id }) => id}
          note={({ kind, id }) => <>{kind === "edge" ? t("收益") : t("工程")} <code>{id}</code></>}
          columns={[
            { header: t("问题"), cell: ({ backtestId, question }) => (backtestId ? <Link to={`/backtests?run=${backtestId}`}>{question}</Link> : question) },
            { header: t("状态"), short: true, cell: ({ status }) => <span className="atlas-chip" data-tone={QUESTION[status].tone}>{QUESTION[status].label}</span> },
            { header: t("结果"), cell: ({ result, registration, source }) => { const written = registration ?? source; return <>{result ?? t("还没有结果")}{written ? <small><Path>{written}</Path></small> : null}</>; } },
          ]}
        />
      ) : <p className="atlas-surface-body">{register.isPending ? t("正在读取。") : t("读不到研究登记。")}</p>}
    </section>
  );
}
