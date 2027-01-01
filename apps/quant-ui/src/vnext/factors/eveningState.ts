import type { EveningList, Sentence } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { gap, language, t } from "../../i18n";
import { beijingTime } from "../../utils/format";

/** A sentence of the evening's files comes in both languages; the page picks one and translates neither. */
export const said = (sentence: Sentence): string => sentence[language];

export const useEveningList = (day?: string) =>
  useApi<EveningList>(["evening-list", day ?? null], day ? `/factors/evening-list?day=${day}` : "/factors/evening-list", undefined, { refetchInterval: 60_000 });

/** Said where the files of an evening, or the records of all of them, do not hold: then there is not one row. */
export const brokenLine = (broken: EveningList["broken"]): string | null => (broken === null ? null
  : broken === "ledger" ? t("名单的记录互相对不上，在有人查看之前不显示任何名单。")
    : broken === "hash" ? t("这一晚的文件和记录的指纹对不上，一行也不显示。")
      : t("这一晚的文件不是应有的样子，一行也不显示。"));

/** What became of the evenings, in a few sentences, and the reasons that the program gave. Nothing beside broken records. */
export function eveningLine({ state, broken, status, newest, days, nextListDay, calendar }: EveningList): { line: string; why: Sentence[] } {
  if (state === "noResult") return { line: t("登记检验的结果现在没有发布、读不了或已作废，所以不显示任何名单。"), why: [] };
  if (broken === "ledger") return { line: "", why: [] };
  const day = status.day ?? "";
  const listed = days.length > 0;
  const step = status.step ? said(status.step) : null;
  const next = nextListDay ?? "";
  /** On a session that is no list day the command only gathers that day's data, which the next list stands on. */
  const gathering = !status.listDay && nextListDay !== null;
  const kept = newest?.verdict !== "kept" ? "" : listed
    ? t("{0} 晚上在限制内排不出名单，沿用上一份。", newest.day) : t("{0} 晚上在限制内排不出名单，现在还没有名单。", newest.day);
  const holds = newest && !newest.holds ? t("{0} 晚上的文件和记录对不上。", newest.day) : "";
  const now = ((): string => {
    switch (status.state) {
      case "collecting":
        if (status.listDay) return t("{0} 晚上的名单正在做：在取数据、算模型要的指标。", day);
        return gathering ? t("{0} 的数据正在收集；下一份名单在 {1} 晚上生成。", day, next) : t("{0} 的数据正在收集。", day);
      case "refused":
        if (status.listDay) return status.nextTry ? t("{0} 晚上暂时不能打分，{1}再试一次。", day, beijingTime(status.nextTry)) : t("{0} 晚上暂时不能打分。", day);
        return status.nextTry ? t("{0} 的数据暂时还不能用，{1}再试一次。", day, beijingTime(status.nextTry)) : t("{0} 的数据暂时还不能用。", day);
      case "noList":
        if (status.listDay) return listed ? t("{0} 晚上结束时没有名单，沿用上一份。", day) : t("{0} 晚上结束时没有名单，现在还没有名单。", day);
        return gathering ? t("{0} 的数据没有取全；这一天本来不出名单。这天的数据如果再也取不到，{1} 的名单可能出不来。", day, next) : t("{0} 的数据没有取全。", day);
      case "stopped": {
        if (status.listDay) return step ? t("{0} 晚上程序出错停了，停在：{1}。", day, step) : t("{0} 晚上程序出错停了。", day);
        const where = step ? t("收集 {0} 的数据时程序出错停了，停在：{1}。", day, step) : t("收集 {0} 的数据时程序出错停了。", day);
        return gathering ? `${where}${gap}${t("这天的数据如果补不上，{0} 的名单可能出不来。", next)}` : where;
      }
      case "torn": return t("运行状态的记录读不了，现在在做什么不知道。");
      case "stale": return t("运行状态的记录是旧的（写于 {0}），之后做了什么不知道。", status.at ? beijingTime(status.at) : "");
      case "missing": return newest ? t("没有运行状态的记录。") : "";
      default: return "";
    }
  })();
  // A sentence about an evening's making, or one that already names the next list, needs no second one.
  const named = (status.state === "collecting" || status.state === "refused") && status.listDay
    || gathering && ["collecting", "noList", "stopped"].includes(status.state);
  const noneSaid = !listed && (kept !== "" || status.state === "noList" && status.listDay);
  const coming = named ? "" : calendar === "unreadable" ? t("交易日历读不了，下一份名单是哪天不知道。")
    : calendar === "ends" ? t("交易日历到这里就结束了，之后没有名单日。")
      : listed ? t("下一份名单在 {0} 晚上生成。", next)
        : noneSaid ? t("第一份名单最早在 {0} 晚上生成。", next) : t("还没有名单。第一份最早在 {0} 晚上生成。", next);
  return {
    line: [kept, holds, now, coming].filter(Boolean).join(gap),
    why: ["refused", "noList", "stopped"].includes(status.state) ? status.why : [],
  };
}
