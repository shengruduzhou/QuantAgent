import type { ModelResult } from "../../api/types";
import { t } from "../../i18n";

/** Rule 4 of section 12 of ALPHA_C37: what stands above a list. One sentence for each of the four verdicts and one for all of them,
 * all five here and nowhere else. "Cannot tell" and "closed" are published alike but for ``inconclusive``. */
export const topSentence = ({ verdict, inconclusive }: Extract<ModelResult, { state: "published" }>): string | null =>
  verdict === "PASS" ? t("开发期达到，尚未独立证实。")
    : verdict === "EFFECTIVE" ? t("开发期大于零，未过的闸门如下，不是独立证实。")
      : verdict !== "FAIL" ? null
        : inconclusive ? t("不能说它跑赢，也不能说没有。") : t("没有跑赢的证据，只供看模型怎样排序。");

/** The sentence for all of them, in the words of the evening's program, so that it is said once: the notes below a list leave it out. */
export const FOR_ALL = t("不是交易建议，不进入任何下单程序；贡献是模型的算术来源，不是原因，也不能跨学习器相加。");
/** Where it is said: above the list, and in an opened breakdown. A second half for the breakdown is a change of these two texts alone. */
export const AT_TOP: string = FOR_ALL;
export const IN_PARTS: string = "";
