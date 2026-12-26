import type { DataSource, DataSources, SourceCheck, SourceTable } from "../api/sources";

const table = (name: string, change: Partial<SourceTable> = {}): SourceTable => ({
  label: null, tablePath: `runtime/data/${name}.parquet`, manifestPath: `runtime/data/${name}.json`, found: true, readable: true, rows: 1_200, stocks: 34, dateStart: "2016-01-04", dateEnd: "2025-08-29",
  builtAt: "2026-12-25T18:50:57Z", sha256: "aaa111", sha256Command: `sha256sum /srv/quant/runtime/data/${name}.parquet`, contentHash: null, ...change,
});

const check = (label: string, state: SourceCheck["state"], change: Partial<SourceCheck> = {}): SourceCheck => ({
  label, state, by: null, parts: 1, apart: [], figure: null, inPart: false, reached: null, unnamed: false, unmade: null, minor: null, ...change,
});

const source = (id: string, label: string, change: Partial<DataSource> = {}): DataSource => ({
  id, subject: "行情", label, version: null, row: "一只股票的一个交易日", holds: `${label}里有什么。`, supplier: "交易所", terms: "只供个人研究，不得再分发", limits: ["有一处不全。"], usedBy: [], renewal: "已经完成，不再改动",
  byHand: null, tables: [table(id)], rows: 1_200, stocks: 34, dateStart: "2016-01-04", dateEnd: "2025-08-29", lost: [], result: "passed", problem: null, by: null, apart: [], checksPaths: [`runtime/data/${id}.checks.json`],
  checks: [check("没有重复", "passed", { figure: "重复 0 行" })], ...change,
});

const YEARS = { by: "year", parts: 11 } as const;
const FAILED = { state: "failed", count: 2, of: 11, runs: [["2016", "2016"], ["2021", "2021"]] } satisfies DataSource["apart"][number];
const SKIPPED = { state: "unmeasured", count: 4, of: 11, runs: [["2017", "2020"]] } satisfies DataSource["apart"][number];
/** One wrong day fails the check of all days; the others keep the source from failing. */
const WRONG = [{ state: "failed", count: 7, of: 105, runs: [["2026-11-25", "2026-11-30"], ["2026-12-09", "2026-12-09"], ["2026-12-14", "2026-12-14"], ["2026-12-25", "2026-12-25"]] }, { state: "unmeasured", count: 81, of: 105, runs: [["2026-07-24", "2026-11-23"]] }] satisfies DataSource["apart"];
const DAYS = { state: "unmeasured", count: 2, of: 4, runs: [["2026-12-22", "2026-12-22"], ["2026-12-25", "2026-12-25"]] } satisfies DataSource["apart"][number];

/** The shape `/api/data/sources` returns, with every kind of result and every reason for it. */
export const SOURCES: DataSources = {
  returnsUntil: "2025-08-29", blindFrom: "2026-05-19", sourcePath: "configs/data_sources.json",
  sources: [
    source("panel", "研究面板", {
      result: "limited", version: "r33", usedBy: ["E1", "GONE"], checksPaths: ["runtime/data/panel.checks.json", "runtime/data/panel.json"],
      tables: [table("train", { label: "训练用的表", rows: 900, sha256: null, sha256Command: null, contentHash: "ccc333" }), table("panel", { label: "评估用的面板" })],
      checks: [check("没有重复", "passed", { figure: "重复 0 行" }), check("ST 有证据", "failed", { figure: "7 行不知道", minor: "这些行不买入。" }), check("和第二来源相同", "limited", { figure: "比了 1,100 行", inPart: true, reached: 0.9958, unnamed: true })],
    }),
    source("closing-snapshots", "收盘快照", {
      result: "limited", terms: null, dateStart: "2026-12-22", dateEnd: "2026-12-25", by: "day", apart: [DAYS],
      byHand: { often: "每个交易日，北京时间 16:20 到 24 点", note: "漏了一天就补不回来。", done: "2026-12-25", through: "2026-12-25", next: "2026-12-28", until: null, canWait: false, steps: [{ does: null, command: "cd /srv/quant && python3 scripts/snapshot.py" }] },
      checks: [check("价格相同", "limited", { by: "day", parts: 4, apart: [DAYS] }), check("停牌和深交所的登记相同", "unmeasured", { by: "day", parts: 4, apart: [{ ...DAYS, count: 4, runs: [["2026-12-22", "2026-12-25"]] }] })],
    }),
    source("later-panel", "之后的行情面板", {
      dateStart: "2026-07-24", dateEnd: "2026-12-25", result: "limited", by: "day", apart: WRONG,
      byHand: { often: "每月一次", note: "两步依次做。", done: "2026-12-26", through: "2026-12-25", next: "2026-12-26", until: "2026-12-29", canWait: true, steps: [{ does: "取日线。", command: "cd /srv/quant && python3 scripts/panel.py fetch" }, { does: "接成一张表。", command: "cd /srv/quant && python3 scripts/panel.py assemble" }] },
      checks: [check("没有重复", "passed"), check("昨收相同", "failed", { by: "day", parts: 105, apart: WRONG })],
    }),
    source("capital", "历史股本", { subject: "公司", dateStart: "1984-07-03" }),
    source("previews", "业绩预告", { subject: "公司", result: "failed", checks: [check("没有重复", "passed"), check("原文都取到了", "failed", { figure: "存下了 9.5% 的公告原文" })] }),
    source("notices", "公告标题", { subject: "公司", dateStart: null, dateEnd: null, rows: null, stocks: null, result: "unmeasured", problem: "otherVersion", checks: [check("取齐了", "unmeasured")] }),
    source("news", "新闻文字稿", {
      subject: "新闻", stocks: 0, dateStart: "2016-02-25", dateEnd: "2026-12-25", result: "limited", by: "year", apart: [FAILED, SKIPPED],
      checks: [check("标题齐全", "limited", { ...YEARS, apart: [FAILED] }), check("正文齐全", "limited", { ...YEARS, apart: [FAILED, SKIPPED], figure: "最低的一年 97.2%" })],
    }),
    source("flows", "资金流", { subject: "资金", result: "unmeasured", problem: "missing", checks: [], checksPaths: [], tables: [table("margin", { label: "融资融券", found: false, sha256: null, sha256Command: null, builtAt: null }), table("blocks", { label: "大宗交易" })] }),
  ],
};
