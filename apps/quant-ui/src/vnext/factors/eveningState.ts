import type { EveningList, Sentence } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { gap, language, t } from "../../i18n";
import { beijingTime } from "../../utils/format";

/** A refusal may name thousands of stocks: past twenty codes in a row, the first twenty and how many there are. */
const CODES = /\d{6}(?:\.[A-Z]{2})?(?:(?:[、，,;]\s*|\s+)\d{6}(?:\.[A-Z]{2})?){20,}/g;
const shortened = (text: string): string => text.replace(CODES, (run) => {
  const codes = run.match(/\d{6}(?:\.[A-Z]{2})?/g) ?? [];
  return t("{0} 等 {1} 只", codes.slice(0, 20).join(t("、")), codes.length);
});

/** A sentence of the evening's files comes in both languages; the page picks one and translates neither. */
export const said = (sentence: Sentence): string => shortened(sentence[language]);

/** ``keepPrevious``: while another day is read, the list of the last one stays, and with it the chooser and the focus on it. */
export const useEveningList = (day?: string, keepPrevious = false) =>
  useApi<EveningList>(["evening-list", day ?? null], day ? `/factors/evening-list?day=${day}` : "/factors/evening-list", undefined, { refetchInterval: 60_000, keepPrevious });

/** Said where the files of an evening, or the records of all of them, do not hold: then there is not one row. */
export const brokenLine = (broken: EveningList["broken"]): string | null => (broken === null ? null
  : broken === "ledger" ? t("名单的记录互相对不上，在有人查看之前不显示任何名单。")
    : broken === "hash" ? t("这一晚的文件和记录的指纹对不上，一行也不显示。")
      : t("这一晚的文件不是应有的样子，一行也不显示。"));

type Later = EveningList["since"][number];

/** The list shown is not the newest evening's: a later list stands, or a later evening came to nothing. */
export const shownIsOld = ({ list, days, since }: EveningList): boolean => list !== null && (since.length > 0 || list.day !== days[0]);

/** One evening without a list that stands, in its own words. ``all``: every reason, not the first one only. */
function told({ day, what, why, hadList }: Later, listed: boolean, all: boolean, next = ""): string[] {
  // no reason of its own: the second computation did not come in time
  if (what === "void") return [hadList ? t("{0} 的名单已作废。", day) : t("{0} 晚上已作废；这一晚本来也没有名单。", day), ...why.length ? why.map(said) : [t("第二遍到下一个信号日 22:00（北京时间）仍没有做成，按作废处理。")], next].filter(Boolean);
  if (what === "once") return [t("{0} 晚上的名单只算过一遍，第二遍还没有做成；两遍相同以后才展示。", day), ...all ? [t("程序下次运行时会自动再算，最晚到下一个名单日的 22:00（北京时间）；到时仍没有算成，这一份作废。你不用做什么。")] : []];
  const reasons = what === "kept" ? [t("在限制内排不出名单。")] : why.map(said);
  return [
    listed ? t("{0} 晚上没有生成名单。", day) : t("{0} 晚上没有生成名单，现在还没有名单。", day),
    reasons.length ? t("原因：{0}", (all ? reasons : reasons.slice(0, 1)).join(gap)) : t("记录里没有写原因。"),
  ];
}

/** What has to be read before the list itself, the one notice of the page: the newest evening and what became of it, every void one
 * after the newest list that stands, and which list is shown. ``below``: the list stands under these words, as on its own page, which
 * gives every reason; elsewhere the first one is enough. */
function noticeOf({ state, broken, days, list, since, voided }: EveningList, below: boolean): string[] {
  if (state === "noResult" || broken === "ledger") return [];
  const shown = list?.day;
  const newest = days[0];
  const old = shown !== undefined && newest !== undefined && shown !== newest;
  if (!since.length && !voided) return old ? [t("这是 {0} 的旧名单，最新一份是 {1}。", shown, newest)] : [];
  const listed = days.length > 0;
  // which list the next one takes for the one before it, said of the newest evening where that one had a list that is void now
  const after = (one: Later): string => {
    if (!below || one !== since[0] || one.what !== "void" || !one.hadList) return "";
    const before = days.find((day) => day < one.day);
    return [before ? t("下一份名单仍把 {0} 的那份当作上一份。", before) : t("下一份从没有持仓开始。"), t("第一次的结果只留作查原因，不要使用。")].join(gap);
  };
  const lines = since.filter((one, at) => at === 0 || one.what === "void").flatMap((one) => told(one, listed, below, after(one)));
  // a void evening asked for by its address, older than the newest list
  if (voided && !since.some(({ day }) => day === voided.day)) lines.push(...told({ ...voided, what: "void", why: voided.why ? [voided.why] : [] }, listed, below));
  const which = !shown ? (since.length && since.every(({ what }) => what !== "void") ? "" : t("没有别的名单可看。"))
    : old ? t("下面是 {0} 的旧名单；最近一份名单是 {1} 的。", shown, newest)
      : !since.length ? "" : below ? t("下面是 {0} 的旧名单。", shown) : t("最近一份名单是 {0} 的旧名单。", shown);
  return [...lines, which].filter(Boolean);
}

export interface EveningWords {
  /** A void evening, or one without a list. */
  notice: string[];
  /** What the command is doing, or what is wrong with what it left. */
  now: string;
  /** When the next list comes; empty where another sentence already names it. */
  coming: string;
  /** All of it in one line, as the start page says it. */
  line: string;
  /** The sentences the program gave beside a state that is not a finished evening, and beside a finished one. */
  why: string[];
  also: string[];
}

/** What became of the evenings, in a few sentences, and what the program said. Nothing beside broken records. */
export function eveningLine(data: EveningList, below = false): EveningWords {
  const { state, broken, status, newest, days, nextListDay, calendar, voided, list, since } = data;
  const nothing = { notice: [], now: "", coming: "", line: "", why: [], also: [] };
  if (state === "noResult") {
    const line = t("登记检验的结果现在没有发布、读不了或已作废，所以不显示任何名单。");
    return { ...nothing, now: line, line };
  }
  if (broken === "ledger") return nothing;
  const day = status.day ?? "";
  const listed = days.length > 0;
  const once = since.some((one) => one.day === day && one.what === "once");
  const made = days.includes(day) || once;
  const step = status.step ? said(status.step) : null;
  const next = nextListDay ?? "";
  const notice = noticeOf(data, below);
  const holds = newest && !newest.holds ? t("{0} 晚上的文件和记录对不上。", newest.day) : "";
  const ofVoid = voided?.day === day || since.some((one) => one.day === day && one.what === "void");
  // "the status is old" says less than that the evening passed without a list
  const outdated = status.state === "stale" && since.some(({ what }) => what === "unrecorded");
  // the notice has the reasons of an evening that ended without a list
  const reasoned = since.some((one) => one.day === day && one.what === "none");
  /** On a session that is no list day the command only gathers that day's data, which the next list stands on. */
  const gathering = !status.listDay && nextListDay !== null;
  const now = ofVoid || outdated ? "" : ((): string => {
    switch (status.state) {
      case "collecting":
        if (made) return step ? t("{0} 晚上的名单已生成，正在再算一遍核对；现在这一步：{1}。", day, step) : t("{0} 晚上的名单已生成，正在再算一遍核对。", day);
        if (status.listDay) return t("{0} 晚上的名单正在做：在取数据、算模型要的指标。", day);
        return gathering ? t("{0} 的数据正在收集；下一份名单按计划在 {1} 晚上生成。", day, next) : t("{0} 的数据正在收集。", day);
      case "refused":
        if (made) return t("{0} 晚上的名单已生成，还没有核对完。", day);
        if (status.listDay) return status.nextTry ? t("{0} 晚上暂时不能打分，{1}再试一次。", day, beijingTime(status.nextTry)) : t("{0} 晚上暂时不能打分。", day);
        return status.nextTry ? t("{0} 的数据暂时还不能用，{1}再试一次。", day, beijingTime(status.nextTry)) : t("{0} 的数据暂时还不能用。", day);
      case "noList":
        if (status.listDay) return "";
        return gathering ? t("{0} 的数据没有取全；这一天本来不出名单。这天的数据如果再也取不到，{1} 的名单可能出不来。", day, next) : t("{0} 的数据没有取全。", day);
      case "stopped": {
        if (status.listDay) return step ? t("{0} 晚上程序出错停了，停在：{1}。", day, step) : t("{0} 晚上程序出错停了。", day);
        const where = step ? t("收集 {0} 的数据时程序出错停了，停在：{1}。", day, step) : t("收集 {0} 的数据时程序出错停了。", day);
        return gathering ? `${where}${gap}${t("这天的数据如果补不上，{0} 的名单可能出不来。", next)}` : where;
      }
      case "halted": return t("程序已经停下（{0} 那一晚），最后一次报告在 {1}；再运行同一条命令即可继续。", day, status.at ? beijingTime(status.at) : "");
      case "torn": return t("运行状态的记录读不了，现在在做什么不知道。");
      case "stale": return t("运行状态的记录是旧的（写于 {0}），之后做了什么不知道。", status.at ? beijingTime(status.at) : "");
      case "missing": return newest ? t("没有运行状态的记录。") : "";
      default: return "";
    }
  })();
  // A sentence about an evening's making, or one that already names the next list, needs no second one.
  const named = !made && (["collecting", "refused", "halted"].includes(status.state) && status.listDay
    || gathering && ["collecting", "noList", "stopped"].includes(status.state));
  const noneSaid = !listed && (notice.length > 0 || status.state === "noList" && status.listDay);
  const coming = named ? "" : calendar === "unreadable" ? t("交易日历读不了，下一份名单是哪天不知道。")
    : calendar === "ends" ? t("交易日历到这里就结束了，之后没有名单日。")
      : listed ? below ? t("下一份按计划在 {0} 晚上。", next) : t("下一份名单按计划在 {0} 晚上生成。", next)
        : noneSaid ? t("第一份名单按计划最早在 {0} 晚上生成。", next) : t("还没有名单。第一份按计划最早在 {0} 晚上生成。", next);
  const finished = status.state === "listed" || status.state === "kept";
  // what the list already says of itself is not said again
  const already = new Set([...(list?.marks ?? []), ...(list?.told ?? []), ...(list?.said ?? [])].map((one) => one.zh));
  // of a list computed once the command's sentences are not passed on: they are about a list that nobody may see yet
  const given = ofVoid || once || reasoned || (status.state === "noList" && status.listDay) ? [] : status.why;
  return {
    notice, now: [holds, now].filter(Boolean).join(gap), coming,
    line: [...notice, holds, now, coming].filter(Boolean).join(gap),
    why: finished ? [] : given.map(said),
    also: finished && (day === list?.day || day === newest?.day) ? given.filter((one) => !already.has(one.zh)).map(said) : [],
  };
}
