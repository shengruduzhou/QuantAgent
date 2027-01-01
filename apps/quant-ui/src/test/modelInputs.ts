import type { InputItem, InputTable, ModelInputs, TableState } from "../api/types";

const table = (id: string, path: string, state: TableState, more: Partial<InputTable> = {}): InputTable => ({ id, path, state, through: null, dropped: [], leftOutYears: [], columns: null, least: null, failedChecks: [], newer: "", proofDays: null, proofFactors: null, passedItems: null, sameBuild: false, unmet: "", aside: 0, notice: null, ...more });

const item = (change: Partial<InputItem> & { id: string }): InputItem => ({
  list: "HQZ", number: "B.1.1.1", group: "B", verdict: "in", columns: [], titleZh: "", titleEn: "", textZh: "", textEn: "",
  formula: "", change: "", reason: "", factors: [], words: "", related: [], fileName: "", fileNameEn: "", daily: "", code: "", whyZh: "", whyEn: "", instead: [], now: (change.verdict ?? "in") === "in" ? "in" : null, gone: [], ...change,
});

export const INPUTS: ModelInputs = {
  items: [
    item({ id: "HQZ:B.1.1.1", columns: ["size"], titleZh: "公司市值", titleEn: "Firm size", textZh: "公司的总市值。", textEn: "The total market value.", formula: "size = ln(raw close x total shares) || ME = raw close x total shares", words: "市值 小市值 size PE", related: ["LWZ:46", "HQZ:B.1.1.2"] }),
    item({ id: "HQZ:B.1.1.2", number: "B.1.1.2", columns: ["turn_20", "turn_120"], titleZh: "换手率均值", titleEn: "Share turnover", textZh: "每天换手多少。", textEn: "Daily turnover." }),
    item({ id: "LWZ:46", list: "LWZ", number: "46", group: "", verdict: "same", titleZh: "市值", titleEn: "Size", textZh: "和第一份目录 B.1.1.1 是同一列。", textEn: "It is the same column as list 1 B.1.1.1.", reason: "equals B.1.1.1" }),
    item({ id: "LWZ:8", list: "LWZ", number: "8", group: "", verdict: "out", titleZh: "现金持有", titleEn: "Cash holdings", textZh: "我们没有这项数据：货币资金。", textEn: "We do not hold the data: cash.", reason: "missing: cash and cash equivalents" }),
    item({ id: "LWZ:3", list: "LWZ", number: "3", group: "", verdict: "same", titleZh: "换手率均值", titleEn: "Share turnover", textZh: "和第一份目录 B.1.1.2 是同一列。", textEn: "It is the same column as list 1 B.1.1.2.", reason: "equals B.1.1.2" }),
    item({ id: "GHZ:ep", list: "GHZ", number: "ep", group: "", verdict: "out", titleZh: "长期增长", titleEn: "Long growth", textZh: "没有分析师数据。", textEn: "No analyst data.", reason: "missing" }),
    item({ id: "own:Alpha101", list: "own", number: "", group: "E", columns: ["alpha001", "alpha002"], titleZh: "Alpha101", titleEn: "Alpha101", factors: ["alpha001", "alpha002"] }),
  ],
  groups: {
    A: { columns: 59, taking: 52, tables: [table("company", "runtime/data/u0/fundamentals/company_items_v1", "awaitingGates", { through: "2025-08-29" })] },
    B: { columns: 3, taking: 3, tables: [table("published", "runtime/data/u0/published_items_v1", "absent")] },
    C: { columns: null, taking: null, tables: [table("intraday", "runtime/data/u0/minute_1m/v1", "otherVersion")] },
    D: { columns: 30, taking: 25, tables: [table("holders", "runtime/data/u0/fundamentals/holders_v5", "unchecked"), table("notices", "runtime/data/u0/notice_index", "building")] },
    E: { columns: 2, taking: 2, tables: [table("library", "runtime/data/gold/full_universe_r33", "built")] },
    F: { columns: 6, taking: 6, tables: [table("panel", "runtime/data/gold/full_universe_r33", "checked", { dropped: ["turn_20"], leftOutYears: ["2010"] })] },
  },
  count: null,
  progress: { noticeTable: false, noticeItems: 4, noticeOut: 0, unused: 0, ready: 2, sampled: 0, open: 5, program: false, settings: false },
  absent: [{ words: "北向 northbound", zh: "北向资金模型不读。", en: "Not read." }],
  blindFrom: "2025-09-01",
  sources: { catalogue: "configs/alpha_c37_catalogue.csv", own: "configs/alpha_c37_own_columns.csv", library: "scripts/e1_econ_test.py" },
};
