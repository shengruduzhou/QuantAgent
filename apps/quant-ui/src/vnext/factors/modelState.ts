import type { QuestionStatus } from "../../api/register";
import type { ApiResponse, ModelInputs } from "../../api/types";
import { t } from "../../i18n";

/** While the server still reads large files, ask again shortly. */
export const untilVerified = {
  refetchInterval: (last: ApiResponse<ModelInputs> | undefined): number | false =>
    (Object.values(last?.data?.groups ?? {}).some((group) => group.tables.some(({ state }) => state === "verifying")) ? 5_000 : false),
};
export const MODEL = "ALPHA_C37";
/** As long as the register says one of these, no return has been looked at. */
export const BEFORE_A_RESULT = new Set<QuestionStatus>(["preparing", "registered", "running"]);
/** The line of the register that is about the model, marked. */
export const MODEL_QUESTION = `/runs?question=${MODEL}#${MODEL}`;

export const tablesLine = ({ ready, sampled, open, unused }: ModelInputs["progress"]): string => {
  const total = ready + sampled + open + unused;
  const parts = [
    t("{0} 张通过了自己的检查", ready),
    sampled ? t("{0} 张只抽查过是否用到未来", sampled) : "",
    unused ? t("{0} 张没有通过、本轮不用", unused) : "",
    open || !unused ? t("{0} 张还没有", open) : "",
  ].filter(Boolean);
  return t("数据表 {0} 张：{1}", total, parts.join(t("，")));
};
export const programLine = ({ program, settings, noticeTable, noticeItems }: ModelInputs["progress"]): string => {
  if (!program) return t("模型程序还不在这份代码里");
  if (settings) return t("模型程序和设置都在这份代码里");
  const open = [
    noticeTable || !noticeItems ? "" : t("公司公告这张数据表通过核对"),
    noticeItems ? t("{0} 项公告指标各自的核对", noticeItems) : "",
    t("用人造数据做最后一次定参"), t("两项独立审计和登记"),
  ].filter(Boolean);
  return t("模型程序在这份代码里；开始检验前还差：{0}", open.join(t("、")));
};
/** An unread register says nothing either way. */
export const testedLine = (status: QuestionStatus | undefined): string =>
  (status === undefined ? t("读不到是否检验过") : status === "blocked" ? t("检验没有跑成") : BEFORE_A_RESULT.has(status) ? t("还没有用任何收益检验过") : t("检验结论见研究问题"));
