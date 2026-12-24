import type { StrategyDefaults, StrategyDraft, StrategyManifestSummary, StrategyValidationIssue } from "../../api/types";
import { t } from "../../i18n";

type Preset = StrategyDraft["researchPreset"];
type Weights = StrategyDraft["objectiveWeights"];
type Change = Partial<StrategyDraft>;

/** Approval belongs to one exact configuration, so it is never part of a draft. */
export type Draft = Omit<StrategyDraft, "humanApproved">;

const BALANCED = {
  factorLibrary: "all_reviewed", model: "ridge", requireGpu: false, factorScreeningMode: "pretrain", horizonBlendMethod: "adaptive_oos",
  topKCandidates: [20, 30, 50], objective: "max_expected_alpha", weighting: "rank", maxWeightPerName: 0.06, maxTurnover: 0.45,
  objectiveWeights: { excessReturn: 0, annualReturn: 0.4, drawdownControl: 0.6 }, riskLimits: { maxDrawdown: 0.15, minSharpe: 1 },
} satisfies Change;

export const PRESETS: ReadonlyArray<{ id: Preset; label: string; values: typeof BALANCED | Change }> = [
  { id: "stable_alpha", label: t("均衡"), values: BALANCED },
  {
    id: "drawdown_first", label: t("先控制回撤"),
    values: { ...BALANCED, objective: "min_variance", maxWeightPerName: 0.05, maxTurnover: 0.35, objectiveWeights: { excessReturn: 0, annualReturn: 0.2, drawdownControl: 0.8 }, riskLimits: { maxDrawdown: 0.1, minSharpe: 0.8 } },
  },
  {
    id: "annual_growth", label: t("先追求收益"),
    values: { ...BALANCED, weighting: "softmax", maxWeightPerName: 0.08, maxTurnover: 0.65, objectiveWeights: { excessReturn: 0, annualReturn: 0.75, drawdownControl: 0.25 }, riskLimits: { maxDrawdown: 0.2, minSharpe: 1 } },
  },
  {
    id: "transparent_baseline", label: t("可解释的对照：Ridge 加少量基础因子"),
    values: { ...BALANCED, factorLibrary: "basic", factorScreeningMode: "evaluate_only", horizonBlendMethod: "primary_only", topKCandidates: [20, 30], objective: "mean_variance", maxTurnover: 0.4 },
  },
];

/** Blank inputs mean the certified build; the page never stores its path. */
export const DEFAULT_DRAFT: Draft = {
  name: "", hypothesis: "", invalidationCriteria: "",
  marketPanelPath: "", labelsPath: "", fundamentalsRoot: "", valuationPath: "", disclosuresPath: "", sectorMapPath: "", synthesizedFactorsPath: "",
  researchPreset: "stable_alpha", ...BALANCED,
  horizons: "1,5,20", primaryHorizon: 5,
  // 80 selection + 20 holdout days, 20 between them for the longest horizon, and one for NAV differencing: 121. Seven folds give 140.
  splitMode: "rolling", nSplits: 7, selectionMinOosDays: 80, selectionMinHoldoutDays: 20,
  topK: 30, stockSelectionModes: ["none"], fundamentalSelectionMode: "off", fundamentalSelectionThreshold: 0.5, fundamentalBlendWeight: 0.4,
  fundamentalThresholdCandidates: [0.35, 0.5], fundamentalBlendCandidates: [0.25, 0.5], selectionMaxCandidates: 64,
  maxPbo: 0.25, minDsrProbability: 0.95, maxSpaPValue: 0.05,
  doTMode: "off", minutePanelPath: "", maxSectorWeight: 0.3, initialCash: 1_000_000,
  // The whole market does not fit in the memory of one workstation.
  universeScope: "pilot", universeSymbols: "", universeSymbolsFile: "", benchmarkSymbol: "",
};

export function horizonsOf(draft: Draft): number[] {
  return draft.horizons.split(",").map(Number).filter(Boolean).sort((a, b) => a - b);
}

export function withHorizons(draft: Draft, horizons: number[]): Change {
  const kept = [...horizons].sort((a, b) => a - b);
  return { horizons: kept.join(","), primaryHorizon: kept.includes(draft.primaryHorizon) ? draft.primaryHorizon : kept[0] };
}

/** Editing anything a preset sets leaves that preset. */
export function withChange(draft: Draft, change: Change): Draft {
  const custom = Object.keys(change).some((key) => key in BALANCED);
  return { ...draft, ...(custom ? { researchPreset: "custom" as const } : {}), ...change };
}

/** Move one weight; the others keep their proportions. Without a benchmark there is no excess to weigh. */
export function withWeight(draft: Draft, key: keyof Weights, value: number): Change {
  const weights = draft.objectiveWeights;
  const others = (["annualReturn", "drawdownControl", ...(draft.benchmarkSymbol ? ["excessReturn"] : [])] as Array<keyof Weights>).filter((item) => item !== key);
  const total = others.reduce((sum, item) => sum + weights[item], 0);
  const next: Weights = { excessReturn: 0, annualReturn: 0, drawdownControl: 0, [key]: value };
  let left = 1 - value;
  others.forEach((item, index) => {
    const share = index === others.length - 1 ? left : (1 - value) * (total ? weights[item] / total : 1 / others.length);
    next[item] = Number(share.toFixed(2));
    left -= next[item];
  });
  return { objectiveWeights: next };
}

export function withoutBenchmark(draft: Draft): Change {
  const { annualReturn, drawdownControl } = draft.objectiveWeights;
  const annual = annualReturn + drawdownControl ? Number((annualReturn / (annualReturn + drawdownControl)).toFixed(2)) : 0.4;
  return { benchmarkSymbol: "", objectiveWeights: { excessReturn: 0, annualReturn: annual, drawdownControl: Number((1 - annual).toFixed(2)) } };
}

/** A saved draft may be from an older schema: unknown fields are dropped, blanks take today's default. */
export function fromSaved(saved: Pick<StrategyManifestSummary, "id" | "draft">): Draft {
  const known = Object.entries(saved.draft).filter(([key, value]) => key in DEFAULT_DRAFT && value !== null);
  const { maxDrawdown, minSharpe } = { ...DEFAULT_DRAFT.riskLimits, ...saved.draft.riskLimits };
  return { ...DEFAULT_DRAFT, ...Object.fromEntries(known), id: saved.id, riskLimits: { maxDrawdown, minSharpe } };
}

/** What is sent: the draft with the certified build filled in where it was left blank. */
export function toRequest(draft: Draft, defaults: StrategyDefaults | null | undefined, humanApproved: boolean): StrategyDraft {
  const listed = draft.universeSymbols || draft.universeSymbolsFile;
  return {
    ...draft,
    marketPanelPath: draft.marketPanelPath || (defaults?.marketPanelPath ?? ""),
    labelsPath: draft.labelsPath || (defaults?.labelsPath ?? ""),
    universeSymbolsFile: listed ? draft.universeSymbolsFile : defaults?.symbolsFile,
    // The fold metrics use one book size; the middle candidate stands for the search.
    topK: draft.topKCandidates[Math.floor(draft.topKCandidates.length / 2)],
    humanApproved,
  };
}

export function candidateCount(draft: Draft): number {
  const searched = draft.fundamentalSelectionMode === "auto" ? draft.fundamentalThresholdCandidates.length * draft.fundamentalBlendCandidates.length : 1;
  return draft.topKCandidates.length * ((draft.stockSelectionModes.includes("none") ? 1 : 0) + (draft.stockSelectionModes.includes("fundamental") ? searched : 0));
}

/** The one change that removes an issue, where the page can make it. */
export function repairFor(issue: StrategyValidationIssue, draft: Draft, defaults: StrategyDefaults | null | undefined): { label: string; change: Change } | null {
  const { field, available = [], minimumSplits, crowded = [] } = issue.evidence ?? {};
  switch (issue.code) {
    case "input_missing":
    case "input_unsafe":
    case "legacy_input":
      if (field === "marketPanelPath" || field === "labelsPath") return defaults ? { label: t("改用认证数据"), change: { marketPanelPath: "", labelsPath: "" } } : null;
      return field ? { label: t("不用这份文件"), change: { [field]: "" } } : null;
    case "input_lineage_mismatch":
    case "labels_unreadable":
    case "labels_unstamped":
    case "labels_without_end_dates":
      return defaults && (draft.marketPanelPath || draft.labelsPath) ? { label: t("改用认证数据"), change: { marketPanelPath: "", labelsPath: "" } } : null;
    case "missing_horizons": {
      const kept = horizonsOf(draft).filter((horizon) => available.includes(horizon));
      return available.length ? { label: t("只用现有周期"), change: withHorizons(draft, kept.length ? kept : available) } : null;
    }
    case "label_end_missing":
      return { label: t("改用 Ridge"), change: { model: "ridge", requireGpu: false } };
    case "insufficient_oos_days":
      return minimumSplits ? { label: t("改为 {0} 折", minimumSplits), change: { nSplits: minimumSplits } } : null;
    case "insufficient_memory":
      return draft.universeScope === "full" && defaults?.symbolsFile ? { label: t("先用试点清单"), change: { universeScope: "pilot", universeSymbols: "", universeSymbolsFile: "" } } : null;
    case "selection_pressure": {
      const kept = draft.topKCandidates.filter((topK) => !crowded.includes(topK));
      return kept.length ? { label: t("去掉这些方案"), change: { topKCandidates: kept } } : null;
    }
    case "benchmark_missing":
    case "benchmark_absent":
      return { label: t("不用基准"), change: withoutBenchmark(draft) };
    case "fundamentals_missing":
      return { label: t("关闭基本面预筛"), change: { fundamentalSelectionMode: "off", stockSelectionModes: ["none"] } };
    default:
      return null;
  }
}
