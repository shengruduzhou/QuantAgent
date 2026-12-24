import type { DiscoveryInputs } from "../../api/types";
import { chinaStamp } from "../../domain/jobs";

/** What the operator decides. The language model and the network are two separate consents. */
export interface DiscoveryDraft {
  horizon: number;
  languageModel: boolean;
  network: boolean;
}

const ROUNDS = 4;
const TEMPLATES_PER_ROUND = 3;
const PROPOSALS_PER_ROUND = 4;

export const defaultDiscovery = (inputs: DiscoveryInputs): DiscoveryDraft => ({
  horizon: inputs.horizons.includes(5) ? 5 : inputs.horizons[0],
  languageModel: false,
  network: false,
});

/** Formulas the run can try, and every one is a trial. The first round always uses templates. */
export const candidateLimit = (draft: DiscoveryDraft): number =>
  draft.languageModel ? TEMPLATES_PER_ROUND + (ROUNDS - 1) * PROPOSALS_PER_ROUND : ROUNDS * TEMPLATES_PER_ROUND;

export function discoveryRequest(draft: DiscoveryDraft, inputs: DiscoveryInputs, now = new Date()): Record<string, unknown> {
  return {
    commandId: "synthesize-factors-v7",
    parameters: {
      market_panel_path: inputs.marketPanelPath,
      labels_path: inputs.labelsPath,
      label_column: `forward_return_${draft.horizon}d`,
      rounds: ROUNDS,
      factors_per_round: TEMPLATES_PER_ROUND,
      validation_fraction: 0.25,
      min_validation_tstat: 3,
      fitness_sample_dates: 400,
      fitness_sample_symbols: 500,
      use_llm: draft.languageModel,
      allow_network: draft.network,
      output_dir: `runtime/reports/factor_discovery/run_${chinaStamp(now)}`,
    },
  };
}
