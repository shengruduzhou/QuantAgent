import type { Healthcheck, OperationsHealth, PipelineHealth } from "../api/operations";

export const cleanHealthcheck: Healthcheck = {
  status: "ok", reason: null, generatedAt: "2026-12-22T18:30:00+09:00", lastWithoutFailures: "2026-12-22",
  checks: 2, findings: [], passed: ["账本哈希链", "当日是否运行"], statedAbove: [], runAgainSince: [], sourcePath: "runtime/paper/fresh_blind/health.json",
};

/** The shape `/api/operations/health` returns for the outage found on 2026-12-22. */
export function operationsHealth(pipeline: Partial<PipelineHealth> = {}): OperationsHealth {
  return {
    generatedAt: "2026-12-22T23:47:38+08:00",
    pipeline: {
      status: "failed",
      reason: "2026-12-22 的运行有 2 步没有完成：目标委托、模拟成交",
      todo: "不用做什么。下一次自动更新会再试。",
      expectedRunDate: "2026-12-22",
      runbook: "docs/OPERATIONS.md",
      sourcePath: "runtime/paper/fresh_blind/daily/2026-12-22_health.json",
      latestRun: {
        runDate: "2026-12-22",
        recordedAt: "2026-12-22T07:30:12+00:00",
        completed: false,
        stages: [
          { id: "data", label: "行情数据", state: "ok", raw: "OK" },
          { id: "orders", label: "目标委托", state: "failed", raw: "FAILED" },
        ],
      },
      outage: { since: "2026-08-10", sessions: 91, unreadableRuns: 0, lastCompletedRun: "2026-08-07" },
      cause: {
        code: "missing_execution_bar", stage: "orders", summary: "有目标股票在执行日没有行情。", detail: null,
        since: "2026-11-26", sessions: 19, todo: "不用做什么。下一次自动更新会再试。", action: "补齐这些股票的 K 线。", path: "/runtime?view=data",
        blocking: [{ symbol: "600000.SH", reason: "没有停牌证据", sessions: 3, first: "2026-12-18", last: "2026-12-22" }],
      },
      healthcheck: { ...cleanHealthcheck, status: "failed", lastWithoutFailures: null, checks: 3, statedAbove: ["当日各步骤"], findings: [
        { id: "panel_integrity", label: "行情完整性", state: "failed", since: "2026-12-18", sessions: 3, todo: "你不用做什么：选股照常进行。", details: [{ text: "6 只股票停止更新", raw: "PANEL_SYMBOLS_STOPPED_WITHOUT_EVIDENCE 6" }] },
      ] },
      ...pipeline,
    },
    datasets: [
      { id: "market_panel", label: "日行情面板", feeds: "打分", cadence: "daily", updatedBy: "每个工作日北京时间 05:00 自动运行 scripts/catchup_supervisor.sh", command: null, checks: ["panel_freshness", "panel_integrity"], scoredFrom: "2025-03-14", coveredThrough: "2026-12-21", sessionsBehind: 1, sourcePath: "runtime/panel.parquet", status: "current", detail: "还差最近 1 个交易日，属于正常节奏" },
      { id: "security_master", label: "证券主表", feeds: "股票清单", cadence: "reference", updatedBy: "没有定时任务，由助手重建（scripts/u0_security_master.py），不用你处理", command: null, checks: [], scoredFrom: null, coveredThrough: "2026-07-26", sessionsBehind: 100, sourcePath: "runtime/master.json", status: "stale", detail: "已有 100 个交易日没有刷新" },
    ],
    prices: { through: "2026-12-22", panel: "2026-12-21", snapshot: "2026-12-22", panelDueOn: "2026-12-23" },
    deadlines: [
      { id: "trading_calendar", label: "交易日历最后一天", consequence: "流水线停止。", action: "延长日历。", sourcePath: "runtime/calendar.parquet", status: "urgent", date: "2026-12-31", daysLeft: 9, sessionsLeft: 7 },
    ],
  };
}

export const healthyPipeline: Partial<PipelineHealth> = {
  status: "healthy", reason: "所有阶段都已完成", todo: null, outage: null, cause: null, healthcheck: cleanHealthcheck,
  latestRun: { runDate: "2026-12-22", recordedAt: "2026-12-22T07:30:12+00:00", completed: true, stages: [{ id: "data", label: "行情数据", state: "ok", raw: "OK" }] },
};
