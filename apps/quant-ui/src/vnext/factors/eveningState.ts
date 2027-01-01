import type { EveningList, Sentence } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { language, t } from "../../i18n";
import { beijingTime } from "../../utils/format";

/** A sentence of the evening's files comes in both languages; the page picks one and translates neither. */
export const said = (sentence: Sentence): string => sentence[language];

export const useEveningList = (day?: string) =>
  useApi<EveningList>(["evening-list", day ?? null], day ? `/factors/evening-list?day=${day}` : "/factors/evening-list", undefined, { refetchInterval: 60_000 });

/** Said where the files of an evening, or the record of them, do not hold: then there is not one row. */
export const brokenLine = (broken: EveningList["broken"]): string | null => (broken === null ? null
  : broken === "ledger" ? t("名单的记录对不上（被改过、写断了或缺了几行），一份名单也不显示。")
    : t("这一晚的文件和记录的指纹对不上，一行也不显示。"));

/** What became of the evenings, in one or two sentences, and the reasons that the program gave. */
export function eveningLine({ status, newest, days, nextListDay }: EveningList): { line: string; why: Sentence[] } {
  const day = status.day ?? "";
  const kept = newest?.verdict === "kept" ? t("{0} 晚上在限制内排不出名单，沿用上一份。", newest.day) : null;
  const line = ((): string => {
    switch (status.state) {
      case "collecting": return t("{0} 晚上的名单正在做：在取数据、算模型要的指标。", day);
      case "refused": return status.nextTry
        ? t("{0} 晚上暂时不能打分，{1}再试一次。", day, beijingTime(status.nextTry))
        : t("{0} 晚上暂时不能打分。", day);
      case "noList": return t("{0} 晚上结束时没有名单，沿用上一份。", day);
      case "stopped": return status.step ? t("{0} 晚上程序出错停了，停在：{1}。", day, said(status.step)) : t("{0} 晚上程序出错停了。", day);
      case "kept": return kept ?? t("{0} 晚上在限制内排不出名单，沿用上一份。", day);
      case "torn": return t("运行状态的记录读不了，现在在做什么不知道。");
      case "stale": return t("运行状态的记录是旧的（写于 {0}），之后做了什么不知道。", status.at ? beijingTime(status.at) : "");
      case "missing": return days.length ? t("没有运行状态的记录。") : "";
      default: return kept ?? "";
    }
  })();
  const waits = !["collecting", "refused"].includes(status.state);
  const next = !waits ? "" : nextListDay ? (days.length ? t("下一份名单在 {0} 晚上生成。", nextListDay) : t("还没有名单。第一份最早在 {0} 晚上生成。", nextListDay)) : t("交易日历读不了，下一份名单是哪天不知道。");
  return { line: [line, next].filter(Boolean).join(language === "en" ? " " : ""), why: ["refused", "noList", "stopped"].includes(status.state) ? status.why : [] };
}
