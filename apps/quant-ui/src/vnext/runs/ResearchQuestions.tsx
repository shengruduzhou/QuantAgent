import { Link } from "react-router-dom";
import { useRegister, type QuestionStatus } from "../../api/register";
import type { Tone } from "../operations/labels";
import { INCONCLUSIVE } from "../research/standing";
import { ScrollTable } from "../workbench/parts";
import { t } from "../../i18n";

export const QUESTION: Record<QuestionStatus, { label: string; tone: Tone }> = {
  preparing: { label: t("准备中"), tone: "neutral" },
  registered: { label: t("已登记，未运行"), tone: "neutral" },
  running: { label: t("进行中"), tone: "neutral" },
  passed: { label: t("通过"), tone: "success" },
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
        <ScrollTable label={t("研究问题")}>
          <thead><tr><th scope="col">{t("问题")}</th><th scope="col">{t("状态")}</th><th scope="col">{t("结果")}</th></tr></thead>
          <tbody>
            {questions.map((item) => (
              <tr key={item.id}>
                <td><strong>{item.backtestId ? <Link to={`/backtests?run=${item.backtestId}`}>{item.question}</Link> : item.question}</strong><small>{item.kind === "edge" ? t("收益") : t("工程")} <code>{item.id}</code></small></td>
                <td><span className="atlas-chip" data-tone={QUESTION[item.status].tone}>{QUESTION[item.status].label}</span></td>
                <td>{item.result ?? t("还没有结果")}{item.registration ? <small><code>{item.registration}</code></small> : null}</td>
              </tr>
            ))}
          </tbody>
        </ScrollTable>
      ) : <p className="atlas-surface-body">{register.isPending ? t("正在读取。") : t("读不到研究登记。")}</p>}
    </section>
  );
}
