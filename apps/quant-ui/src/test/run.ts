import type { JobSummary, JudgedRun, RunResult } from "../api/types";

/** One run on certified data that walked the whole pipeline and failed a check. */
export const JOB: JobSummary = {
  id: "job_1", type: "strategy-pipeline", status: "succeeded", commandId: "run-full-real-training-v7",
  createdAt: "2026-12-20T02:00:00+00:00", outputPaths: [], terminal: true, progress: 1, elapsedSeconds: 95,
};

export const RUN: JudgedRun = {
  runId: "run_abc123", strategyId: "alpha-one", strategyVersion: "20261220T020000Z", strategyName: "多因子周频", jobId: "job_1",
  outputDir: "runtime/reports/strategy_studio/alpha_one/runs/run_1", createdAt: "2026-12-20T02:00:00+00:00", attempts: 1, job: JOB,
  standing: "failed", standingReasons: ["没有达到预先登记的标准"],
  conclusion: {
    outcome: "not_accepted", headline: "走完全程，但没有通过验收", promotable: false,
    reasons: ["最大单一因子占比：实测 71.54%，要求 不超过 60%"], remediation: "这是研究结论，不是故障。",
  },
};

export const RESULT: RunResult = {
  status: "complete", outputDir: RUN.outputDir, conclusion: RUN.conclusion, standing: RUN.standing, standingReasons: RUN.standingReasons,
  stages: [
    { id: "training", label: "滚动样本外训练", present: true, path: "x/metrics.json", sizeBytes: 1024 },
    { id: "backtest", label: "A 股回测", present: false, path: "reports/walk_forward_backtest.json" },
  ],
  acceptance: {
    passedCount: 1, totalCount: 2, sourcePath: "x/acceptance_report.json",
    gates: [
      { name: "rank_ic_mean", label: "Rank IC 均值", outcome: "passed", measured: "0.1122", requirement: "大于 0" },
      { name: "single_factor_dominance", label: "最大单一因子占比", outcome: "failed", measured: "71.54%", requirement: "不超过 60%" },
      { name: "benchmark", label: "基准对照", outcome: "not_required", measured: "没有", requirement: "没有要求" },
    ],
  },
  governance: { pbo: 0.057, dsrProbability: 0.951, spaPValue: 0, observedDays: 111, cumulativeTrials: 3, selectedCandidate: "持仓 10 只", sourcePath: "x/selection_governance.json" },
  training: {
    rankIcMean: 0.1122, icir: 1.58, hitRate: 0.5088, foldCount: 8, horizons: [1, 5, 20], featureCount: 8, evaluatedDays: 160,
    dataRange: { start: "2016-07-29", end: "2017-03-28" }, sampleWarning: "只有 160 个评估交易日，不到一年，年化数字不稳定。", sourcePath: "x/metrics.json",
  },
  backtest: { navPoints: 48, nav: [{ datetime: "2017-01-03", nav: 1_000_000, drawdown: 0, benchmarkNav: null }], totalReturn: 0.0196, maxDrawdown: -0.0117, orderCount: 28, skippedOrderCount: 644, sourcePath: "x/walk_forward_backtest.json" },
  candidates: [{ id: "none_top_10", label: "持仓 10 只", selected: true, annualisedReturn: 0.3087, netReturnAfterCosts: 0.11, maxDrawdown: -0.0535, sharpe: 2.77, tradeCount: 169, sourcePath: "x/paper_report.json" }],
  artifacts: { count: 114, sizeBytes: 45_000_000 },
};

export const WITHDRAWN_RUN: JudgedRun = {
  ...RUN, runId: "run_old", strategyName: "端到端验证", standing: "withdrawn",
  standingReasons: ["在执行时钟修复之前生成，成交时点有误", "当时的裁决也是未通过"],
};
