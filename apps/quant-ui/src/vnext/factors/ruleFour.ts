import type { ModelResult } from "../../api/types";
import { t } from "../../i18n";

/** The fixed words of an evening's list: ALPHA_C37, section 12, fourth supplement, point (9), which replaces the five sentences of rule 4.
 * Word for word as there (a test reads them out of the document), all here and nowhere else; nothing is added to one, and none is
 * shortened or split. Lists made after ALPHA_F37 is registered will want other words for the last sentence at the top and for the day
 * beside a list; that is not so yet. */
export const topSentence = ({ verdict, inconclusive }: Extract<ModelResult, { state: "published" }>): string | null =>
  verdict === "PASS" ? t("这套选股办法在 2019 年到 2025 年 8 月的历史数据上，扣除成本后达到了事先定下的目标。这段历史以前的研究已经用过，还没有用新的日子独立证实。")
    : verdict === "EFFECTIVE" ? t("这套选股办法在 2019 年到 2025 年 8 月的历史数据上，扣除成本后跑赢了对照，但没有达到事先定下的目标；没有通过的条件列在下面。这段历史以前的研究已经用过，所以这不是独立的证实。")
      : verdict !== "FAIL" ? null
        : inconclusive ? t("在 2019 年到 2025 年 8 月的历史数据上，扣除成本后，不能说这套选股办法跑赢了对照，也不能说没有跑赢。")
          : t("在 2019 年到 2025 年 8 月的历史数据上，没有证据表明这套选股办法扣除成本后跑赢了对照。名单只供看模型怎样排序。");

/** After it, at the top, for all four verdicts. */
export const FOR_ALL = t("这不是买卖建议，也不会进入任何下单程序。‘对照’是在同样的日子把当时可以买的股票全部买下，每只金额相同，同样扣除成本。名单里的股票后来涨了还是跌了，没有人计算，以后也不计算。");

/** Beside a list whose model has learned up to ``LEARNT``, which the sentence names; of another model it would not be true. */
export const LEARNT = "2024-12-04";
export const MODEL_AGE = t("这个模型只学到 2024 年 12 月 4 日为止的数据；这份名单的日子离那一天，已经超过研究检验过的最长间隔（约一年）。");

/** On the rounding of three inputs in the study (fifth supplement, point 6); the program writes it with every list of the model of test year 2025,
 * and the page shows it under the table, only where the list's own words hold it. */
export const ROUNDING = t("研究时，模型的三项输入在一部分股票上受到计算机微小计算误差的影响；这里已经去掉。按 2025 年 1 至 8 月逐日比较，得分最高的 250 只平均有 4 至 5 只与研究时不同，最多 15 只。");

/** Wherever contributions are shown, in sight at the same time. */
export const ON_PARTS = t("贡献只说明分数在算术上来自哪些输入，不是股票涨跌的原因。四种方法各算各的，贡献不能相加。");
