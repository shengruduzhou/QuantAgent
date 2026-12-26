import type { InputItem, ModelInputs } from "../api/types";

const item = (change: Partial<InputItem> & { id: string }): InputItem => ({
  list: "HQZ", number: "B.1.1.1", group: "B", verdict: "in", columns: [], titleZh: "", titleEn: "", textZh: "", textEn: "",
  formula: "", change: "", reason: "", sameAs: null, sameKind: null, factors: [], ...change,
});

export const INPUTS: ModelInputs = {
  items: [
    item({ id: "HQZ:B.1.1.1", columns: ["size"], titleZh: "公司市值", titleEn: "Firm size", textZh: "公司的总市值。", textEn: "The total market value.", formula: "size = ln(raw close x total shares)" }),
    item({ id: "HQZ:B.1.1.2", number: "B.1.1.2", columns: ["turn_20", "turn_120"], titleZh: "换手率均值", titleEn: "Share turnover", textZh: "每天换手多少。", textEn: "Daily turnover." }),
    item({ id: "LWZ:46", list: "LWZ", number: "46", group: "", verdict: "same", titleZh: "市值", titleEn: "Size", sameAs: "size", sameKind: "equal", reason: "equals B.1.1.1" }),
    item({ id: "LWZ:8", list: "LWZ", number: "8", group: "", verdict: "out", titleZh: "现金持有", titleEn: "Cash holdings", textZh: "我们没有这项数据：货币资金。", textEn: "We do not hold the data: cash.", reason: "missing: cash and cash equivalents" }),
    item({ id: "own:Alpha101", list: "own", number: "", group: "E", columns: ["alpha001", "alpha002"], titleZh: "Alpha101", titleEn: "Alpha101", factors: ["alpha001", "alpha002"] }),
  ],
  groups: {
    A: { columns: 59, tables: [{ id: "company", path: "runtime/data/u0/fundamentals/company_items_v1", state: "checked" }] },
    B: { columns: 3, tables: [{ id: "published", path: "runtime/data/u0/published_items_v1", state: "absent" }] },
    C: { columns: null, tables: [{ id: "intraday", path: "runtime/data/u0/minute_1m/v1", state: "otherVersion" }] },
    D: { columns: 30, tables: [{ id: "holders", path: "runtime/data/u0/fundamentals/holders_v5", state: "unchecked" }, { id: "notices", path: "runtime/data/u0/notice_index", state: "building" }] },
    E: { columns: 2, tables: [{ id: "library", path: "runtime/data/gold/full_universe_r33", state: "built" }] },
    F: { columns: 6, tables: [{ id: "panel", path: "runtime/data/gold/full_universe_r33", state: "built" }] },
  },
  sources: { catalogue: "configs/alpha_c37_catalogue.csv", own: "configs/alpha_c37_own_columns.csv", library: "scripts/e1_econ_test.py" },
};
