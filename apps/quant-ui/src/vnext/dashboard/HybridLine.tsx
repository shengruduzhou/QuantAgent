import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { useRegister, type ResearchQuestion } from "../../api/register";
import type { ModelResult } from "../../api/types";
import { t } from "../../i18n";
import { formatPercent } from "../../utils/format";
import { doNotQuoteAlone, moreOrLess, reached } from "../factors/judged";
import { brokenLine, eveningLine, useEveningList } from "../factors/eveningState";
import { MODEL, useModelResult } from "../factors/modelState";
import { QUESTION } from "../runs/ResearchQuestions";
import { points } from "./GoalInterval";

/** Before a run is published: the state in a few words, from the research register. */
function waiting({ status, excess, expected }: ResearchQuestion): string {
  if (status === "preparing") return t("正在准备，还没有用任何收益检验过。");
  if (status === "registered") return t("已经登记，等着运行唯一一次检验。");
  if (status === "running") return expected ? t("检验正在运行，预计 {0} 出结论。", expected) : t("检验正在运行。");
  if (status === "blocked") return t("检验没有跑完或没有跑成，没有结论。");
  return excess ? t("检验结果：{0}。扣除成本后每年比等权组合{1}（95% 区间 {2} 到 {3}）。结果还没有发布到工作台。", QUESTION[status].label, moreOrLess(excess.point), points(excess.low), points(excess.high))
    : t("检验结果：{0}。结果还没有发布到工作台。", QUESTION[status].label);
}

/** The published run: the goal first, then the excess after costs with its interval and years, then the largest fall. */
function published(result: Extract<ModelResult, { state: "published" }>): string[] {
  const goal = reached(result.conditions);
  const { excess, start, end, model } = result;
  return [
    goal === null ? t("目标达没达到，记录里判不出来。") : goal ? t("目标达到。") : t("目标没有达到：{0} 项条件里有 {1} 项没有达到。", result.conditions.length, result.conditions.filter(({ passed }) => passed === false).length),
    start && end ? t("扣除成本后每年比等权组合{0}（95% 区间 {1} 到 {2}），{3} 至 {4}。", moreOrLess(excess.point), points(excess.low), points(excess.high), start.slice(0, 7), end.slice(0, 7))
      : t("扣除成本后每年比等权组合{0}（95% 区间 {1} 到 {2}），检验区间没有记录。", moreOrLess(excess.point), points(excess.low), points(excess.high)),
    model.fall === null ? t("最大跌幅没有记录。") : t("最大跌幅 {0}。", formatPercent(model.fall)),
    doNotQuoteAlone(result) ?? "",
  ].filter(Boolean);
}

/** The last list and the next one, or that tonight's is being made, or why there is none. */
function Evening(): JSX.Element | null {
  const answer = useEveningList();
  const data = answer.data?.data;
  if (!data) return answer.error ? <span>{t("读不到晚间名单。")}</span> : null;
  return (
    <>
      {data.list ? <span>{t("最近一份名单：{0}，{1} 只。", data.list.day, data.list.rows.length)}</span> : null}
      <span>{brokenLine(data.broken) ?? eveningLine(data).line}</span>
      <Link className="ops-link" to="/factors?view=list">{t("看晚间名单")}<ArrowRight size={12} aria-hidden="true" /></Link>
    </>
  );
}

/** On the first screen of the start page and on the models page: the study the owner waits for. A published result counts before
 * what the register says, which is written by hand and may be behind. */
export function HybridLine(): JSX.Element | null {
  const register = useRegister();
  const answer = useModelResult();
  const question = register.data?.data.questions?.find(({ id }) => id === MODEL);
  const result = answer.data?.data;
  if (register.isPending || answer.isPending) return null;
  return (
    <p className="atlas-surface ops-hybrid">
      <strong>{t("混合模型")}</strong>
      {answer.error ? <span>{t("读不到检验结果。")}</span>
        : result?.state === "published" ? published(result).map((part) => <span key={part}>{part}</span>)
          : <span>{result?.state === "unreadable" ? t("结果已经发布，但读不了或被改过，不显示数字。") : question ? waiting(question) : t("读不到研究登记。")}</span>}
      <Link className="ops-link" to="/factors?view=model">{t("看输入与结果")}<ArrowRight size={12} aria-hidden="true" /></Link>
      <Evening />
    </p>
  );
}
