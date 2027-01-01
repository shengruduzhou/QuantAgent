import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { useRegister, type ResearchQuestion } from "../../api/register";
import { t } from "../../i18n";
import { MODEL } from "../factors/modelState";
import { QUESTION } from "../runs/ResearchQuestions";
import { points } from "./GoalInterval";

/** The hybrid's state in a few words, from the research register alone. */
function said({ status, excess }: ResearchQuestion): string {
  if (status === "preparing") return t("正在准备，还没有用任何收益检验过。");
  if (status === "registered") return t("已经登记，等着运行唯一一次检验。");
  if (status === "running") return t("检验正在运行。");
  if (status === "blocked") return t("检验没有跑完或没有跑成，没有结论。");
  return excess ? t("检验结果：{0}。每年比等权组合多 {1} 个百分点，95% 区间 {2} 至 {3}。", QUESTION[status].label, points(excess.point), points(excess.low), points(excess.high))
    : t("检验结果：{0}。", QUESTION[status].label);
}

/** On the first screen of the start page: the study the owner waits for. */
export function HybridLine(): JSX.Element | null {
  const register = useRegister();
  const question = register.data?.data.questions?.find(({ id }) => id === MODEL);
  if (register.isPending) return null;
  return (
    <p className="atlas-surface ops-hybrid">
      <strong>{t("混合模型")}</strong>
      <span>{question ? said(question) : t("读不到研究登记。")}</span>
      <Link className="ops-link" to="/factors?view=model">{t("看输入与结果")}<ArrowRight size={12} aria-hidden="true" /></Link>
    </p>
  );
}
