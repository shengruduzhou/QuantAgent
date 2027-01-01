import type { Register } from "../api/register";

/** The shape `/api/register` returns. */
export const REGISTER: Register = {
  goal: { since: "2026-12-24", excessPoints: 10, aspirationPoints: 30, text: "每年比等权组合多赚至少 10 个百分点。", comparison: "可交易股票的等权组合" },
  decisions: {
    open: [{ id: "schedule", asked: "2026-12-23", question: "是否每晚自动抓收盘快照？", why: "漏掉的一天补不回来。",
      choices: [{ answer: "同意设置", effect: "每晚自动抓。", advised: true }, { answer: "先不设", effect: "由 Claude 手工抓。" }], silence: "对话结束后就没有人抓。", answered: null, answer: null, source: "docs/OPERATIONS.md" }],
    answered: [{ id: "backup", asked: "2026-12-24", question: "是否启用备用名单？", why: "否则没有新行情。", answered: "2026-12-24", answer: "启用，最多 10 个交易日。", source: "docs/ROADMAP.md" }],
  },
  questions: [
    { id: "E1", kind: "edge", title: "价量因子选股", question: "每周选 50 只能不能跑赢等权？", status: "inconclusive", result: "数据分不清。", comparison: "可交易股票的等权组合", registration: "docs/research/preregistrations/E1.md", backtestId: "bt_e1" },
    { id: "FUND", kind: "edge", title: "公开财报选股", question: "只用财报能不能多赚 3 个百分点？", status: "preparing", result: null, comparison: "同一批可选股票的等权组合", registration: null, backtestId: null },
  ],
  deviations: [{ id: "D-F3", title: "恢复整理期排除", note: "你决定的。" }],
  sourcePath: "configs/register.json",
  deviationsPath: "docs/research/ledgers/EXPERIMENT_LEDGER.md",
};
