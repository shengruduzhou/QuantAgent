import type { Contribution, EveningList, ListedStock, ModelResult } from "../api/types";

/** Made-up evening lists for the tests: no real stock score, place or result. */
export const stock = (at: number, over: Partial<ListedStock> = {}): ListedStock => ({
  symbol: `60000${at}.SH`, name: `样本${at}`, industry: at % 2 ? "银行" : "电子", sizeThird: (["small", "middle", "large"] as const)[at % 3], place: at + 1, score: 0.4 - at / 100,
  ranks: { ridge: 0.495 - at / 100, trees: 0.3 - at / 10, small: -0.2, gru: at / 10 }, isNew: at % 2 === 0, kept: null, ...over,
});

/** A stock of the last list that stands on this one without having been chosen. */
export const keptStock = (at: number): ListedStock => stock(at, { place: null, score: null, ranks: null, isNew: false, kept: { zh: "除权变动还没有查明。", en: "Its ex-rights step is not settled yet." } });

export const pair = (zh: string, en: string): { zh: string; en: string } => ({ zh, en });
export const ROUNDED = { zh: "研究时，模型的三项输入在一部分股票上受到计算机微小计算误差的影响；这里已经去掉。按 2025 年 1 至 8 月逐日比较，得分最高的 250 只平均有 4 至 5 只与研究时不同，最多 15 只。", en: "In the study, tiny calculation errors made by the computer affected three of the model's inputs for some of the stocks; they are removed here. Compared day by day from January to August 2025, 4 to 5 of the 250 highest-scoring stocks differ from the study on average, and at most 15." };
export const NO_ADVICE = pair("不是交易建议，不进入任何下单程序；贡献是模型的算术来源，不是原因，也不能跨学习器相加。",
  "This is no advice to trade and goes into no order program; the contributions are where the model's numbers come from, not causes, and must not be added across learners.");

const STATUS: EveningList["status"] = { state: "listed", day: "2027-01-12", listDay: true, step: null, why: [], nextTry: null, nextListDay: "2027-01-19", at: "2027-01-12T23:00:00+08:00" };

export function evening(over: Partial<EveningList> = {}, status: Partial<EveningList["status"]> = {}): EveningList {
  return {
    state: "listed", broken: null, days: ["2027-01-12", "2027-01-05"], void: [], voided: null, since: [], newest: { day: "2027-01-12", verdict: "list", holds: true }, calendar: "ok", nextListDay: "2027-01-19", sourcePath: "runtime/paper/hybrid_evening",
    list: {
      day: "2027-01-12", before: "2027-01-05", lastTraining: "2024-12-04", scored: 3000, rows: [0, 1, 2, 3].map((at) => stock(at)),
      said: [NO_ADVICE, pair("这个模型只学到 2024 年 12 月 4 日为止的数据；这份名单的日子离那一天，已经超过研究检验过的最长间隔（约一年）。", "This model has learned only from data up to 4 December 2024. The day of this list is further from that date than the longest gap the study tested (about one year)."), ROUNDED, pair("供应商晚录的增减持未计入。", "Late trades are not counted.")], marks: [pair("分钟线不全。", "Minute bars incomplete.")], told: [pair("一项公告缺。", "One notice is missing.")],
    },
    ...over, status: { ...STATUS, ...status },
  };
}

export const NOTHING: Partial<EveningList> = { state: "none", days: [], void: [], voided: null, since: [], newest: null, list: null };

export const CONTRIBUTIONS: Contribution[] = [
  { learner: "ridge", groupId: "company", contribution: 0.0123 }, { learner: "trees", groupId: "company", contribution: -0.004 }, { learner: "small", groupId: "market", contribution: 0.5 },
  { learner: "trees", groupId: "same", contribution: 0.002 }, { learner: "gru", groupId: "path", contribution: -0.25 },
];

export const RESULT = {
  state: "published", verdict: "EFFECTIVE", inconclusive: false, standing: "effective", standingReasons: ["条件没有全部达到"], excess: { point: 7.5, low: 1.25, high: 13.5 },
  conditions: [{ id: "a", label: "区间下端高于 0", passed: true, measured: "1.25" }, { id: "b", label: "最差一年", passed: false, measured: "34%" }],
  priceSteps: { state: "checked", correction: 0.1, worse: null }, model: { growth: 0.2, fall: -0.3 }, start: "2019-01-02", end: "2025-08-29",
} as unknown as ModelResult;
