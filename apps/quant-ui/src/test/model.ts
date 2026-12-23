import type { ModelDetail } from "../api/types";

/** A model with a training record; override what the test is about. */
export function model(over: Partial<ModelDetail> = {}): ModelDetail {
  return {
    id: "model_1", name: "v9/ridge", modelType: "ridge", createdAt: "2026-12-01T02:00:00Z",
    trainStart: "2019-01-02", trainEnd: "2023-12-29", evaluationStart: "2024-01-02", evaluationEnd: "2024-12-31",
    horizons: [5], featureCount: 158, sampleCount: 120_000, dataset: "runtime/data/gold/full_universe_r29/dataset.parquet",
    path: "runtime/models/registry/model_1.json", runPath: "runtime/reports/strategy_studio/a/runs/run_abc123",
    standing: "unverified", standingReasons: ["没有预先登记的裁决"],
    metrics: [{ key: "rank_ic_mean", label: "Rank IC 均值", value: 0.031, unit: "number" }], trainingCurve: [],
    files: [{ path: "runtime/models/registry/model_1.json", sizeBytes: 1370, modifiedAt: "2026-12-01T02:00:00Z" }],
    ...over,
  };
}
