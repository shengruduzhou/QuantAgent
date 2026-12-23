import { expect, test } from "vitest";
import type { StrategyDefaults, StrategyValidationIssue } from "../../api/types";
import { DEFAULT_DRAFT, candidateCount, fromSaved, repairFor, toRequest, withChange, withHorizons, withWeight, withoutBenchmark, type Draft } from "./draft";

const CERTIFIED: StrategyDefaults = {
  marketPanelPath: "runtime/r29/panel.parquet", labelsPath: "runtime/r29/labels.parquet", symbolsFile: "runtime/pilot.txt",
  horizons: [1, 5, 20], start: "2016-01-04", end: "2026-07-23", rows: 10, symbols: 5790,
};
const issue = (code: string, evidence?: StrategyValidationIssue["evidence"]): StrategyValidationIssue => ({ code, severity: "blocking", title: "", detail: "", evidence });
const repaired = (code: string, evidence?: StrategyValidationIssue["evidence"], over: Partial<Draft> = {}, defaults: StrategyDefaults | null = CERTIFIED): Partial<Draft> | undefined =>
  repairFor(issue(code, evidence), { ...DEFAULT_DRAFT, ...over }, defaults)?.change;

test("blank inputs are sent as the certified build, and filled ones as they are", () => {
  expect(toRequest(DEFAULT_DRAFT, CERTIFIED, false)).toMatchObject({
    marketPanelPath: "runtime/r29/panel.parquet", labelsPath: "runtime/r29/labels.parquet", universeSymbolsFile: "runtime/pilot.txt", topK: 30, humanApproved: false,
  });
  const own = toRequest({ ...DEFAULT_DRAFT, labelsPath: "runtime/mine.parquet", universeSymbols: "600519.SH", topKCandidates: [10, 80] }, CERTIFIED, true);
  // Naming stocks directly must not add the pilot list behind the user's back.
  expect(own).toMatchObject({ labelsPath: "runtime/mine.parquet", universeSymbols: "600519.SH", universeSymbolsFile: "", topK: 80, humanApproved: true });
  expect(toRequest(DEFAULT_DRAFT, null, false)).toMatchObject({ marketPanelPath: "", labelsPath: "" });
});

test("each problem the page can fix offers exactly the change that fixes it", () => {
  expect(repaired("missing_horizons", { missing: [60], available: [1, 5, 20] }, { horizons: "5,60", primaryHorizon: 60 })).toEqual({ horizons: "5", primaryHorizon: 5 });
  expect(repaired("missing_horizons", { missing: [60], available: [1, 5] }, { horizons: "60", primaryHorizon: 60 })).toEqual({ horizons: "1,5", primaryHorizon: 1 });
  expect(repaired("label_end_missing")).toEqual({ model: "ridge", requireGpu: false });
  expect(repaired("insufficient_oos_days", { minimumSplits: 6 })).toEqual({ nSplits: 6 });
  expect(repaired("selection_pressure", { crowded: [80] }, { topKCandidates: [20, 80] })).toEqual({ topKCandidates: [20] });
  expect(repaired("selection_pressure", { crowded: [80] }, { topKCandidates: [80] })).toBeUndefined();
  expect(repaired("insufficient_memory", undefined, { universeScope: "full" })).toMatchObject({ universeScope: "pilot" });
  expect(repaired("insufficient_memory")).toBeUndefined();
  expect(repaired("legacy_input", { field: "labelsPath" })).toEqual({ marketPanelPath: "", labelsPath: "" });
  expect(repaired("input_missing", { field: "sectorMapPath" })).toEqual({ sectorMapPath: "" });
  expect(repaired("labels_unstamped", undefined, { labelsPath: "runtime/mine.parquet" })).toEqual({ marketPanelPath: "", labelsPath: "" });
  // The certified files are already in use, or do not exist here: nothing to switch to.
  expect(repaired("labels_unstamped")).toBeUndefined();
  expect(repaired("input_missing", { field: "labelsPath" }, {}, null)).toBeUndefined();
  // Another model does not help here: no label may run up to a sealed window unproven.
  expect(repaired("labels_without_end_dates", undefined, { labelsPath: "runtime/mine.parquet" })).toEqual({ marketPanelPath: "", labelsPath: "" });
  expect(repaired("labels_without_end_dates")).toBeUndefined();
  // Only a longer labels file adds clean days; the page must not suggest a way around the sealed ones.
  expect(repaired("panel_too_short")).toBeUndefined();
});

test("weights always total one, and there is no excess without a benchmark", () => {
  const total = (draft: Partial<Draft>): number => Object.values(draft.objectiveWeights ?? {}).reduce((sum, value) => sum + value, 0);
  const plain = withWeight(DEFAULT_DRAFT, "annualReturn", 0.7);
  expect(plain.objectiveWeights).toEqual({ excessReturn: 0, annualReturn: 0.7, drawdownControl: 0.3 });
  const benchmarked: Draft = { ...DEFAULT_DRAFT, benchmarkSymbol: "000300.SH", objectiveWeights: { excessReturn: 0.45, annualReturn: 0.3, drawdownControl: 0.25 } };
  for (const value of [0, 0.35, 0.95]) expect(total(withWeight(benchmarked, "excessReturn", value))).toBeCloseTo(1, 10);
  expect(withoutBenchmark(benchmarked)).toMatchObject({ benchmarkSymbol: "", objectiveWeights: { excessReturn: 0 } });
  expect(total(withoutBenchmark(benchmarked))).toBeCloseTo(1, 10);
  expect(total(withoutBenchmark({ ...benchmarked, objectiveWeights: { excessReturn: 1, annualReturn: 0, drawdownControl: 0 } }))).toBeCloseTo(1, 10);
});

test("a preset is left the moment one of its values changes, and only then", () => {
  expect(withChange(DEFAULT_DRAFT, { model: "ft_transformer" }).researchPreset).toBe("custom");
  expect(withChange(DEFAULT_DRAFT, { hypothesis: "换一个假设" }).researchPreset).toBe("stable_alpha");
  expect(withChange(DEFAULT_DRAFT, { model: "ridge", researchPreset: "drawdown_first" }).researchPreset).toBe("drawdown_first");
});

test("a draft saved by an older version opens without its retired fields", () => {
  const saved = { ...DEFAULT_DRAFT, name: "旧策略", outputDir: "runtime/x", trainingDatasetPath: "runtime/y", humanApproved: true, sectorMapPath: null, riskLimits: { maxDrawdown: 0.2, minSharpe: 0.5, maxTurnover: 0.4 } };
  const opened = fromSaved({ id: "old", draft: saved });
  expect(opened).toMatchObject({ id: "old", name: "旧策略", sectorMapPath: "", riskLimits: { maxDrawdown: 0.2, minSharpe: 0.5 } });
  expect(Object.keys(opened).sort()).toEqual([...Object.keys(DEFAULT_DRAFT), "id"].sort());
  expect(Object.keys(opened.riskLimits)).toEqual(["maxDrawdown", "minSharpe"]);
});

test("removing the primary horizon picks one that remains", () => {
  expect(withHorizons(DEFAULT_DRAFT, [20, 1])).toEqual({ horizons: "1,20", primaryHorizon: 1 });
});

test("every searched portfolio is counted", () => {
  expect(candidateCount(DEFAULT_DRAFT)).toBe(3);
  expect(candidateCount({ ...DEFAULT_DRAFT, stockSelectionModes: ["none", "fundamental"], fundamentalSelectionMode: "auto" })).toBe(3 * (1 + 4));
  expect(candidateCount({ ...DEFAULT_DRAFT, stockSelectionModes: ["none", "fundamental"], fundamentalSelectionMode: "fixed" })).toBe(6);
});
