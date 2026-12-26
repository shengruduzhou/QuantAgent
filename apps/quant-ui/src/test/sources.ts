import type { DataSource, DataSources, SourceTable } from "../api/sources";

const table = (name: string, change: Partial<SourceTable> = {}): SourceTable => ({
  label: null, tablePath: `runtime/data/${name}.parquet`, manifestPath: `runtime/data/${name}.json`, found: true, counted: true, rows: 1_200, dateStart: "2016-01-04", dateEnd: "2025-08-29",
  builtAt: "2026-12-25T18:50:57Z", fingerprint: "aaa111", ...change,
});

const source = (id: string, label: string, change: Partial<DataSource> = {}): DataSource => ({
  id, subject: "行情", label, row: "一只股票的一个交易日", holds: `${label}里有什么。`, supplier: "交易所", terms: "只供个人研究，不得再分发", limits: ["有一处不全。"], usedBy: [], renewal: "已经完成，不再改动", commands: [],
  tables: [table(id)], rows: 1_200, stocks: 34, dateStart: "2016-01-04", dateEnd: "2025-08-29", days: null, result: "passed", otherVersion: false, checksPaths: [`runtime/data/${id}.checks.json`],
  checks: [{ label: "没有重复", state: "passed", except: [], figure: "重复 0 行" }], ...change,
});

/** The shape `/api/data/sources` returns, with every kind of result. */
export const SOURCES: DataSources = {
  returnsUntil: "2025-08-29", blindFrom: "2026-05-19", sourcePath: "configs/data_sources.json",
  sources: [
    source("panel", "研究面板", {
      result: "limited", usedBy: ["E1", "GONE"], checksPaths: ["runtime/data/panel.checks.json", "runtime/data/panel.json"], commands: ["cd /srv/quant && python3 scripts/panel.py"],
      tables: [table("train", { label: "训练用的表", counted: false, rows: 900 }), table("panel", { label: "评估用的面板" })],
      checks: [{ label: "没有重复", state: "passed", except: [], figure: "重复 0 行" }, { label: "每天都比对过", state: "limited", except: [{ state: "unchecked", of: ["2026-12-22", "2026-12-25"] }], figure: null }, { label: "ST 有证据", state: "failed", except: [], figure: "7 行不知道" }],
    }),
    source("capital", "历史股本", { subject: "公司", dateStart: "1984-07-03", days: 4 }),
    source("notices", "业绩预告", { subject: "公司", dateStart: null, dateEnd: null, rows: null, stocks: null, terms: null, result: "unknown", otherVersion: true, checks: [{ label: "取齐了", state: "unknown", except: [], figure: null }] }),
    source("news", "新闻文字稿", {
      subject: "新闻", stocks: 0, dateStart: "2016-02-25", dateEnd: "2026-12-25", result: "limited",
      checks: [{ label: "标题齐全", state: "limited", except: [{ state: "failed", of: ["2016", "2021"] }], figure: null }, { label: "正文齐全", state: "limited", except: [{ state: "failed", of: ["2021"] }, { state: "unchecked", of: ["2017", "2018"] }], figure: null }],
    }),
    source("flows", "资金流", { subject: "资金", result: "missing", checks: [], checksPaths: [], tables: [table("margin", { label: "融资融券", found: false, fingerprint: null, builtAt: null }), table("blocks", { label: "大宗交易" })] }),
  ],
};
