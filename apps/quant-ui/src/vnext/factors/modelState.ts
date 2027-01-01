import type { QuestionStatus } from "../../api/register";
import type { ApiResponse, ModelInputs, ModelResult } from "../../api/types";
import { useApi } from "../../hooks/useApi";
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

export const tablesLine = ({ ready, sampled, open, unused, verifying }: ModelInputs["progress"]): string => {
  const total = ready + sampled + open + unused;
  // A table whose files are still being checked is not one that has not passed.
  if (verifying) return t("数据表 {0} 张：文件指纹核对中", total);
  const parts = [
    t("{0} 张通过了自己的检查", ready),
    sampled ? t("{0} 张只抽查过是否用到未来", sampled) : "",
    unused ? t("{0} 张没有通过、本轮不用", unused) : "",
    open || !unused ? t("{0} 张还没有", open) : "",
  ].filter(Boolean);
  return t("数据表 {0} 张：{1}", total, parts.join(t("，")));
};
/** What is still missing is what the register says: once the study is registered or running, nothing is said to be missing. */
export function programLine({ program, settings }: ModelInputs["progress"], status: QuestionStatus | undefined): string {
  if (!program) return t("模型程序还不在这份代码里");
  if (status === "registered") return t("模型程序在这份代码里；已经登记，还没有运行");
  if (status === "running") return t("模型程序在这份代码里；已经登记，正在运行");
  if (status === "preparing") return settings ? t("模型程序和设置都在这份代码里；开始检验前还差：预演和登记") : t("模型程序在这份代码里；开始检验前还差：用人造数据做最后一次定参、预演和登记");
  return settings ? t("模型程序和设置都在这份代码里") : t("模型程序在这份代码里");
}
/** The published run of the one real test; null until there is one. */
export const useModelResult = () => useApi<ModelResult | null>(["model-result"], "/factors/model-result", undefined, { refetchInterval: (last) => (last?.data ? false : 60_000) });

/** An unread register says nothing either way. A published run is a test whatever the register still says. */
export const testedLine = (status: QuestionStatus | undefined, published: boolean): string =>
  (published ? (status && BEFORE_A_RESULT.has(status) ? t("结果已经发布，研究登记还没有更新") : t("检验结论见“检验结果”"))
    : status === undefined ? t("读不到是否检验过") : status === "blocked" ? t("检验没有跑成") : BEFORE_A_RESULT.has(status) ? t("还没有用任何收益检验过") : t("检验结论见“检验结果”"));
