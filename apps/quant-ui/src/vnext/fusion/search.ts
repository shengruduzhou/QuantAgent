import type { FusionOptions } from "../../api/types";

/** What the operator decides. Paths, controls and the trial count are not among them. */
export interface SearchDraft {
  factors: string[];
  horizon: number;
  topK: number;
  folds: number;
  costBps: number;
  genetic: boolean;
}

/** Random weightings a real blend has to beat; the command's own default. */
const RANDOM_CONTROLS = 8;
export const MIN_FACTORS = 2;

export const defaultDraft = (options: FusionOptions): SearchDraft => ({
  factors: options.factors.map(({ name }) => name),
  horizon: options.horizons.includes(5) ? 5 : options.horizons[0],
  topK: 30,
  folds: 4,
  costBps: options.roundTripCostBps,
  genetic: true,
});

/** Every scheme the command will enumerate. All of them count as trials, controls included. */
export function trialPlan(draft: SearchDraft): { total: number; parts: string } {
  const fitted = draft.genetic ? 4 : 3;
  return {
    total: 1 + fitted + RANDOM_CONTROLS + draft.factors.length,
    parts: `${fitted} 种拟合权重，1 个等权，${RANDOM_CONTROLS} 个随机权重，${draft.factors.length} 个单因子`,
  };
}

/** China time to the second, so every search gets a directory of its own. */
const stamp = (now: Date): string =>
  new Date(now.getTime() + 8 * 3_600_000).toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-");

export function searchRequest(draft: SearchDraft, options: FusionOptions, now = new Date()): Record<string, unknown> {
  return {
    commandId: "search-factor-fusion",
    parameters: {
      factor_panel_path: options.panelPath,
      forward_returns_path: options.labelsPath,
      // One control sets both, so a return is never annualised over the wrong holding period.
      horizon_days: draft.horizon,
      forward_column: `forward_return_${draft.horizon}d`,
      factor_names: draft.factors.join(","),
      single_factor_baselines: draft.factors.length,
      random_controls: RANDOM_CONTROLS,
      include_genetic: draft.genetic,
      top_k: draft.topK,
      n_folds: draft.folds,
      transaction_cost_bps: draft.costBps,
      output_dir: `runtime/reports/fusion/search_${stamp(now)}`,
    },
  };
}
