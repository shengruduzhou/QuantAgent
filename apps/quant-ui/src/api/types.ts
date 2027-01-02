export type DataStatus = "ready" | "partial" | "empty" | "error" | "stale" | "unavailable";

export interface DataIssue {
  code: string;
  message: string;
  path?: string | null;
  recoverable?: boolean;
}

/** Beside a list that was made from the index of the result files. */
export interface IndexState {
  /** When the index was made; null without one. */
  indexedAt: string | null;
  /** A newer one is being made: the list may lack the latest files. */
  refreshing: boolean;
  /** The last attempt to make a newer one failed. */
  refreshFailed: boolean;
}

export interface ApiResponse<T> {
  status: DataStatus;
  data: T;
  issues: DataIssue[];
  provenance?: Record<string, unknown> & Partial<IndexState>;
}

export interface Page<T> {
  items: T[];
  /** Exact count, or null when more pages remain and the true total is unknown. */
  total: number | null;
  /** False means `total` is null and only `loadedCount` is known. */
  totalIsExact?: boolean;
  /** Rows fetched so far; a lower bound on the true total. */
  loadedCount?: number;
  page: number;
  pageSize: number;
  hasNext: boolean;
}

export interface JobStage {
  id: string;
  label: string;
  startedAt: string;
  completedAt?: string | null;
  status: "running" | "completed" | "stopped";
  message?: string | null;
  progress?: number | null;
}

export interface JobResources {
  cpuPercent?: number | null;
  rssBytes?: number | null;
  gpuMemoryMiB?: number | null;
  threads?: number | null;
  childProcesses?: number | null;
  sampledAt?: string | null;
}

/** A named cause with the evidence it was derived from, never a bare exit code. */
export interface JobFailure {
  code: string;
  title: string;
  detail: string;
  remediation: string;
  retryable: boolean;
  evidence?: string | null;
  logTail: string[];
  exitCode?: number | null;
  signal?: number | null;
}

/**
 * How a run concluded without succeeding.
 *
 * `rejected` — a pre-registered gate tested the candidate and refused it. That
 * is a result, not a fault: the evidence is intact and worth reading.
 * `blocked` — the run could not be executed as configured, so nothing was
 * tested. It carries a remediation instead of evidence.
 */
export interface JobVerdict {
  verdict: "rejected" | "blocked";
  code: string;
  title: string;
  stage?: string;
  reasons: string[];
  remediation?: string;
  metrics?: Record<string, unknown>;
  evidencePaths?: string[];
  decidedAt?: string;
}

export interface JobSummary {
  id: string;
  /** What a finished strategy run's numbers may be used for; null for any other job. */
  standing?: ResultStanding | null;
  /** The research run it belongs to, where one is registered: only then is there a page to open. */
  runId?: string | null;
  type: string;
  status: string;
  commandId: string;
  createdAt: string;
  startedAt?: string | null;
  finishedAt?: string | null;
  progress?: number | null;
  message?: string | null;
  outputPaths: string[];
  error?: string | null;
  parameters?: Record<string, unknown>;
  labels?: Record<string, string>;
  retryOf?: string | null;
  attempt?: number;
  stage?: string | null;
  stages?: JobStage[];
  lastOutputAt?: string | null;
  resources?: JobResources | null;
  exitCode?: number | null;
  exitStatusObserved?: boolean;
  failure?: JobFailure | null;
  verdict?: JobVerdict | null;
  pid?: number | null;
  workerPid?: number | null;
  adopted?: boolean;
  terminal?: boolean;
  elapsedSeconds?: number | null;
  canRetry?: boolean;
  /** Its files still look the way the job left them. */
  canDeleteOutputs?: boolean;
}

export interface ConnectionStatus {
  id: string;
  label: string;
  variables: string[];
  note: string;
  connected: boolean;
  source: "session" | "environment" | "none";
  /** Short one-way hash per configured variable, never the key itself. */
  fingerprints: Record<string, string>;
}

export interface StrategyObjectiveWeights {
  excessReturn: number;
  annualReturn: number;
  drawdownControl: number;
}

export interface StrategyRiskLimits {
  maxDrawdown: number;
  minSharpe: number;
}

export interface StrategyDraft {
  id?: string | null;
  name: string;
  hypothesis: string;
  invalidationCriteria: string;
  marketPanelPath: string;
  labelsPath: string;
  fundamentalsRoot?: string | null;
  valuationPath?: string | null;
  disclosuresPath?: string | null;
  sectorMapPath?: string | null;
  synthesizedFactorsPath?: string | null;
  factorLibrary: "all_reviewed" | "basic" | "alpha101" | "alpha181" | "cicc_ashare80";
  model: "ridge" | "ft_transformer";
  researchPreset: "stable_alpha" | "drawdown_first" | "annual_growth" | "transparent_baseline" | "custom";
  horizons: string;
  primaryHorizon: number;
  horizonBlendMethod: "adaptive_oos" | "balanced" | "short_tactical" | "long_fundamental" | "primary_only";
  splitMode: "rolling" | "expanding";
  nSplits: number;
  requireGpu: boolean;
  topK: number;
  topKCandidates: number[];
  stockSelectionModes: Array<"none" | "fundamental">;
  fundamentalSelectionMode: "auto" | "fixed" | "off";
  fundamentalSelectionThreshold: number;
  fundamentalBlendWeight: number;
  fundamentalThresholdCandidates: number[];
  fundamentalBlendCandidates: number[];
  selectionMaxCandidates: number;
  selectionMinOosDays: number;
  selectionMinHoldoutDays: number;
  maxPbo: number;
  minDsrProbability: number;
  maxSpaPValue: number;
  factorScreeningMode: "off" | "evaluate_only" | "pretrain";
  doTMode: "off" | "daily_swing" | "intraday" | "both";
  minutePanelPath?: string | null;
  maxWeightPerName: number;
  maxSectorWeight: number;
  maxTurnover: number;
  objective: "max_expected_alpha" | "mean_variance" | "min_variance";
  weighting: "equal" | "rank" | "softmax";
  initialCash: number;
  universeScope: "full" | "pilot";
  universeSymbols?: string | null;
  universeSymbolsFile?: string | null;
  benchmarkSymbol?: string | null;
  objectiveWeights: StrategyObjectiveWeights;
  riskLimits: StrategyRiskLimits;
  humanApproved: boolean;
}

export interface StrategyValidationIssue {
  code: string;
  severity: "blocking" | "warning";
  title: string;
  detail: string;
  evidence?: {
    /** The draft field an input issue is about. */
    field?: string;
    missing?: number[];
    available?: number[];
    minimumSplits?: number;
    crowded?: number[];
  };
}

export interface StrategyValidation {
  councilProtocolVersion: number;
  councilPolicyFingerprint: string;
  valid: boolean;
  issues: StrategyValidationIssue[];
  /** The days this run would be judged on and the last price its labels read; null when no fold fits. */
  evaluation: { start: string; end: string; days: number; readsUntil: string | null } | null;
  availableHorizons: number[];
  decisionCouncil: Array<{ id: string; label: string; status: "ready" | "approved" | "waiting" | "blocked"; finding: string }>;
}

export interface StrategyManifestSummary {
  id: string;
  version: string;
  name: string;
  createdAt: string;
  trustClass: "research_only";
  contentHash?: string | null;
  path: string;
  valid: boolean;
  humanApproved: boolean;
  draft: StrategyDraft;
  versionCount?: number;
  firstCreatedAt?: string;
  updatedAt?: string;
  runCount?: number;
  lastRun?: StrategyRun | null;
  versions?: StrategyManifestSummary[];
  runs?: StrategyRun[];
}

/** One launched execution of one strategy version. */
export interface StrategyRun {
  runId: string;
  strategyId: string;
  strategyVersion: string;
  strategyName: string;
  jobId: string;
  outputDir: string;
  createdAt: string;
  /** A retry writes into the same directory: one run, several attempts. */
  attempts: number;
  job?: JobSummary | null;
}

/** A run with its conclusion and what its numbers may still be used for. */
export interface JudgedRun extends StrategyRun, StandingFields {
  conclusion: RunConclusion;
}

export interface RunConclusion {
  outcome: "accepted" | "not_accepted" | "rejected" | "blocked" | "incomplete" | "no_evidence";
  headline: string;
  reasons: string[];
  remediation: string;
  promotable: boolean;
}

export interface RunGate {
  name: string;
  label: string;
  outcome: "passed" | "failed" | "unmeasured" | "not_required";
  measured: string;
  requirement: string;
}

export interface RunResult extends StandingFields {
  status: "complete" | "rejected" | "blocked" | "partial" | "empty" | "absent";
  outputDir: string;
  conclusion: RunConclusion;
  stages: Array<{ id: string; label: string; present: boolean; path: string | null; sizeBytes?: number | null }>;
  acceptance?: { gates: RunGate[]; passedCount: number; totalCount: number; sourcePath: string } | null;
  governance?: {
    pbo: number | null;
    dsrProbability: number | null;
    spaPValue: number | null;
    observedDays: number | null;
    cumulativeTrials: number | null;
    selectedCandidate: string | null;
    sourcePath: string;
  } | null;
  training?: {
    rankIcMean: number | null;
    icir: number | null;
    hitRate: number | null;
    foldCount: number | null;
    horizons: number[];
    featureCount: number | null;
    evaluatedDays: number | null;
    dataRange: { start: string | null; end: string | null };
    sampleWarning: string | null;
    sourcePath: string;
  } | null;
  backtest?: {
    navPoints: number;
    nav: EquityPoint[];
    totalReturn: number | null;
    maxDrawdown: number | null;
    orderCount: number | null;
    skippedOrderCount: number | null;
    sourcePath: string;
  } | null;
  candidates?: Array<{
    id: string;
    label: string;
    selected: boolean;
    annualisedReturn: number | null;
    netReturnAfterCosts: number | null;
    maxDrawdown: number | null;
    sharpe: number | null;
    tradeCount: number | null;
    sourcePath: string;
  }>;
  artifacts?: { count: number; sizeBytes: number };
}

export interface StrategyRunDetail extends StrategyRun {
  result: RunResult;
}

export interface RunComparison {
  runs: Array<Pick<JudgedRun, "runId" | "strategyId" | "strategyName" | "createdAt" | "conclusion" | keyof StandingFields>>;
  metrics: Array<{
    key: string;
    label: string;
    group: string;
    direction: "higher" | "lower" | null;
    unit: "percent" | "number" | "count";
    values: Array<number | null>;
    bestIndex: number | null;
  }>;
  gates: Array<{ name: string; label: string; values: Array<Omit<RunGate, "name" | "label"> | null> }>;
  /** What makes these runs incomparable; no cell is marked better when set. */
  differences: string[];
}

export interface StrategyLaunchResult {
  job: JobSummary;
  strategy: StrategyManifestSummary;
  run: StrategyRun;
}

/** The certified build a new strategy starts from. */
export interface StrategyDefaults {
  marketPanelPath: string;
  labelsPath: string;
  symbolsFile: string | null;
  horizons: number[];
  start: string;
  end: string;
  rows: number;
  symbols: number;
}

export interface SearchEntity {
  id: string;
  label: string;
  detail: string;
  path: string;
  /** Stocks only. */
  delisted?: boolean;
  /** Models and backtests only. */
  standing?: ResultStanding;
}

export interface SearchGroup {
  type: string;
  label: string;
  items: SearchEntity[];
}

export interface GlobalSearchResult {
  query: string;
  groups: SearchGroup[];
}

export interface EventEnvelope {
  schemaVersion: "quantagent.event.v1";
  eventId: string;
  eventType: string;
  topic: string;
  occurredAt: string;
  source: string;
  sequence: number;
  correlationId?: string | null;
  payload: Record<string, unknown>;
}

/** What a persisted result may be used for; decided by the API, never by a page. */
/** `effective`: an advantage above zero without every condition for the next stage. */
/** `control`: the comparison book of an experiment; no verdict is open on it. */
export type ResultStanding = "withdrawn" | "failed" | "effective" | "passed" | "unverified" | "control";

export interface StandingFields {
  standing: ResultStanding;
  standingReasons: string[];
}

export interface Preregistration {
  experiment: string;
  verdict: string;
  /** It failed on an interval that contains zero: the data cannot tell. */
  inconclusive: boolean;
  criteria: Array<{ id: string; label: string; passed: boolean | null; measured: string | null }>;
  /** Percentage points per year over the control, with the 95% interval; null where the verdict has no such rule. */
  excess: { point: number; low: number; high: number } | null;
  /** How the registration measures that excess; null where it is the difference of the two annualised returns. */
  measure: string | null;
  sourcePath: string;
}

/** A judged book beside the big indexes and with its market risk sold in index futures. A description: it decides nothing. */
export interface AgainstIndexes {
  /** Cash kept for the margin of the futures, as a share of the stocks. */
  reserve: number;
  beside: Array<{
    code: string;
    annualReturn: number;
    maxDrawdown: number;
    /** Percentage points per year over the index, with the 95% interval. */
    excess: { point: number; low: number; high: number };
    /** Largest fall of the book's value relative to the index: a positive magnitude. */
    behind: number;
    beta: number;
  }>;
  /** Not hedged, but with as much cash as a hedged account keeps. */
  sameCash: { annualReturn: number; maxDrawdown: number };
  /** `discount` and `fees` in percentage points of the whole account per year; below zero is a cost. */
  hedged: Array<{ id: string; annualReturn: number; maxDrawdown: number; beta: number; discount: number; fees: number }>;
}

export interface BacktestSummary extends StandingFields {
  id: string;
  name: string;
  /** The registered question it answers; null for a run nobody registered, and for a control. */
  title: string | null;
  /** What came out, with its limits, in the words of the register; null where title is. */
  conclusion: string | null;
  startDate: string | null;
  endDate: string | null;
  namesHeld: number | null;
  /** How many stocks the list of a signal day holds; only for a comparison book, whose size changes. */
  namesPerSignal: { fewest: number; most: number; average: number } | null;
  /** The equal-weight comparison book of an experiment, not a strategy. */
  isReference: boolean;
  initialCash: number | null;
  totalReturn: number | null;
  annualReturn: number | null;
  /** Positive magnitude. */
  maxDrawdown: number | null;
  sharpe: number | null;
  calmar: number | null;
  turnover: number | null;
  tradeCount: number | null;
  fillCount: number | null;
  /** Total trading cost in CNY; null = not recorded, never "zero cost". */
  totalCost: number | null;
  totalCostBasis: string | null;
  slippageCost: number | null;
  benchmark: { mode: string; source: string; annualizedReturn: number | null; caveat: string | null } | null;
  path: string;
  trustClass: string;
  /** What the data could not know, in words. */
  trustNote: string | null;
  validationStatus: "verified" | "unverified" | "invalid";
  manifestPath: string | null;
  capabilities: { equity: boolean; trades: boolean };
  timingSemantics: string;
  timingCanonical: boolean;
  /** Quarantined holdout windows the evaluation window overlaps. */
  quarantineOverlap: string[];
  /** The pre-registered experiment that judged this run, when there is one. */
  preregistration: Preregistration | null;
  /** Null where nobody promised the comparison, and for the control. */
  againstIndexes: AgainstIndexes | null;
}

export interface EquityPoint {
  datetime: string;
  nav: number;
  drawdown: number | null;
  benchmarkNav: number | null;
}

/** One order of a backtest's blotter; null = the blotter does not record it. */
export interface BacktestTrade {
  id: string;
  datetime: string;
  symbol: string;
  name: string | null;
  action: "BUY" | "SELL" | "UNKNOWN";
  price: number | null;
  quantity: number | null;
  amount: number | null;
  cost: number | null;
  positionAfter: number | null;
  pnl: number | null;
  status: string | null;
  reason: string | null;
}

export interface BacktestTrades extends Page<BacktestTrade> {
  sourcePath?: string;
  /** Every order of the blotter by outcome, not only the ones on this page. */
  outcomes: Array<{ status: string; reason: string | null; count: number }>;
  issues: DataIssue[];
}

export interface KlineBar {
  datetime: string;
  symbol: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume?: number | null;
  amount?: number | null;
}

export type FactorState = "measured" | "not_computable" | "unmeasured";
/** What was wrong with the input of a reading: the average price makes it void, what the volume does to it was not measured. */
export type FactorFault = "average_price" | "volume";

export interface Factor {
  name: string;
  /** A second name the training pipeline uses for the same formula. */
  alias: string | null;
  family: string;
  description: string | null;
  /** What the code computes, as text. */
  formula: string | null;
  /** The quantities that go up and down with the value of the factor. */
  rises: string[];
  falls: string[];
  codeLocation: string | null;
  state: FactorState;
  /** Set on a reading only. Such a reading is no ground to use the factor. */
  fault: FactorFault | null;
  /** Why it could not be computed, or what is wrong with its reading. */
  note: string | null;
  rankIc: number | null;
  icir: number | null;
  dates: number;
  evaluation: string | null;
}

export interface FactorEvaluation {
  id: string;
  sourcePath: string;
  evaluatedAt: string;
  horizonDays: number | null;
  dataset: string;
}

/** What a discovery run reads. Always the certified panel. */
export interface DiscoveryInputs {
  marketPanelPath: string;
  labelsPath: string;
  horizons: number[];
  start: string;
  quarantinedFrom: string;
  rows: number | null;
  symbols: number | null;
  /** Null when the trial ledger does not verify. */
  priorTrials: number | null;
}

export interface FactorLibrary {
  factors: Factor[];
  evaluations: FactorEvaluation[];
  /** Evaluations on disk that cannot be quoted, and why. */
  unused: { path: string; reason: string }[];
  caveats: string[];
  discovery: DiscoveryInputs | null;
}

export interface DiscoveryCandidate {
  name: string;
  formula: string | null;
  description: string | null;
  accepted: boolean;
  trainRankIc: number | null;
  validationRankIc: number | null;
  reason: string;
}

export interface FactorDiscovery extends StandingFields {
  id: string;
  path: string;
  finishedAt: string | null;
  horizonDays: number | null;
  /** Rounds the language model answered; null when it was not asked. */
  modelRounds: number | null;
  cumulativeTrials: number | null;
  candidates: DiscoveryCandidate[];
}

export interface FactorReview {
  id: string;
  action: "approve" | "revise" | "reject" | "deprecate";
  note: string;
  createdAt: string;
}

export interface ModelSummary extends StandingFields {
  id: string;
  name: string;
  modelType: string;
  createdAt: string;
  trainStart: string | null;
  trainEnd: string | null;
  evaluationStart: string | null;
  evaluationEnd: string | null;
  horizons: number[];
  featureCount: number | null;
  sampleCount: number | null;
  /** The training panel the run recorded. */
  dataset: string | null;
  path: string;
  /** The run directory; its backtest, if any, is `<runPath>/backtest`. */
  runPath: string;
}

export interface ModelMetric {
  key: string;
  label: string;
  value: number;
  unit: "ratio" | "count" | "number";
}

export interface TrainingPoint {
  epoch: number;
  loss: number | null;
  validationLoss: number | null;
}

export interface ModelDetail extends ModelSummary {
  metrics: ModelMetric[];
  trainingCurve: TrainingPoint[];
  files: Array<{ path: string; sizeBytes: number; modifiedAt: string }>;
}

export interface SystemResources {
  cpuPercent?: number | null;
  memoryPercent?: number | null;
  memoryUsedBytes?: number | null;
  memoryTotalBytes?: number | null;
  gpus: Array<{
    index: number;
    name: string;
    utilizationPercent?: number | null;
    memoryUsedMiB?: number | null;
    memoryTotalMiB?: number | null;
    temperatureC?: number | null;
    powerDrawW?: number | null;
  }>;
}

/* ---------------------------------------------------------------- fusion --- */

/** One evaluated blend from a factor-fusion search. */
export interface FusionCandidate {
  id: string;
  label: string;
  scheme: string;
  /** Never read the training segment: they exist to be beaten. */
  isControl: boolean;
  onFrontier: boolean;
  weights: Record<string, number>;
  metrics: {
    observations: number;
    annualReturn: number;
    excessReturn: number;
    maxDrawdown: number;
    sharpe: number;
    averageTurnover: number;
    robustness: number;
  };
  robustnessBreakdown: {
    foldConsistency: number | null;
    overfittingResistance: number | null;
    deflatedSharpeProbability: number | null;
    regimeConsistency: number | null;
  };
  folds: Array<{
    foldIndex: number;
    trainStart: string;
    trainEnd: string;
    testStart: string;
    testEnd: string;
    weights: Record<string, number>;
    metrics: { excessReturn?: number; maxDrawdown?: number };
  }>;
}

export interface FusionSearch extends StandingFields {
  /** The directory name. */
  id: string;
  path: string;
  generatedAt: string | null;
  evaluation: { start: string; end: string } | null;
  horizonDays: number | null;
  topK: number | null;
  nTrials: number | null;
  headline: string;
  /** The search's own choice, the only candidate its significance checks judged. */
  preferred: { id: string; label: string; isControl: boolean; excessReturn: number | null } | null;
}

export interface NamedFactor {
  name: string;
  label: string;
}

export interface FusionSearchDetail extends FusionSearch {
  acceptance: { passedCount: number; totalCount: number; gates: RunGate[] } | null;
  caveats: string[];
  trials: { run: number | null; prior: number | null; cumulative: number | null };
  transactionCostBps: number | null;
  benchmark: string | null;
  preference: Record<string, number>;
  factors: NamedFactor[];
  candidates: FusionCandidate[];
}

export interface FusionCurves {
  dates: string[];
  series: Record<string, Array<number | null>>;
}

/** The only inputs a new search is offered. */
export interface FusionOptions {
  panelPath: string;
  labelsPath: string;
  sourcePath: string;
  factors: NamedFactor[];
  horizons: number[];
  start: string;
  end: string;
  quarantinedFrom: string;
  rows: number | null;
  symbols: number | null;
  /** Cost of replacing one holding under the older and the current stamp duty. */
  roundTripCostBps: number;
  roundTripCostBpsNow: number;
  /** Trials already counted against this research family; null when the ledger cannot be read. */
  priorTrials: number | null;
}

/* --------------------------------------------------------------- council --- */

export type CouncilVerdict = "pass" | "warn" | "blocked" | "unknown";

export interface CouncilRole {
  id: string;
  label: string;
  domain: string;
  /** What this agent is allowed to block — it may not block outside it. */
  vetoScope: string;
  veto: boolean;
  phase: "data_admission" | "research_validation" | "portfolio_delivery" | "independent_decision";
  introducedInProtocol: number;
}

export interface CouncilRoster {
  protocolVersion: number;
  policyFingerprint: string;
  protocolEffectiveAt: string;
  roles: CouncilRole[];
  thresholds: Record<string, number>;
}

export interface CouncilOverride {
  subjectType: string;
  subjectId: string;
  subjectContentHash: string;
  candidateId: string | null;
  roleId: string;
  findingHash: string;
  originalVerdict: CouncilVerdict;
  verdict: Exclude<CouncilVerdict, "unknown">;
  reason: string;
  author: string;
  protocolVersion: number;
  policyFingerprint: string;
  recordedAt: string;
  effective?: boolean;
  scopeStatus?: string;
}

export interface CouncilFinding {
  roleId: string;
  verdict: CouncilVerdict;
  headline: string;
  detail: string;
  evidence: Record<string, unknown>;
  nextAction: string;
  findingHash: string;
  /** Present when a human overruled this agent; the original verdict is kept. */
  override?: {
    verdict: Exclude<CouncilVerdict, "unknown">;
    reason: string;
    author: string;
    recordedAt: string;
    replacedVerdict: CouncilVerdict;
    findingHash: string;
  };
}

export interface CouncilReview {
  protocolVersion: number;
  policyFingerprint: string;
  protocolEffectiveAt: string;
  subject: {
    type: string;
    id: string;
    path: string | null;
    contentHash: string;
    candidateId: string | null;
    candidateLabel: string | null;
  };
  roles: CouncilRole[];
  thresholds: Record<string, number>;
  findings: CouncilFinding[];
  decision: {
    state: "PROMOTABLE" | "PROMOTABLE_WITH_WARNINGS" | "INSUFFICIENT_EVIDENCE" | "BLOCKED";
    summary: string;
    blockedRoles: string[];
    unknownRoles: string[];
    warnedRoles: string[];
    overriddenRoles: string[];
    researchMayContinue: boolean;
    eligibleForHumanGate: boolean;
    liveEligible: false;
  };
  overrides: CouncilOverride[];
}

/** A list an input of the hybrid model comes from: the two published catalogues (the second in two parts) or our own. */
export type InputList = "HQZ" | "LWZ" | "GHZ" | "own";
export interface InputItem {
  id: string;
  list: InputList;
  /** The number of the item in its list; empty for our own columns. */
  number: string;
  /** A to F; empty for an item that is not taken in. */
  group: string;
  verdict: "in" | "same" | "out";
  columns: string[];
  titleZh: string;
  titleEn: string;
  /** What it measures, or why it is not used. Empty where nobody has written it. */
  textZh: string;
  textEn: string;
  /** Word for word from the item-by-item table, in English, as are `change` and `reason`. */
  formula: string;
  change: string;
  reason: string;
  /** Names that the factor lab explains one by one. */
  factors: string[];
  /** Words a reader may search for, in both languages, and the other items of the same kind. */
  words: string;
  related: string[];
  /** The Chinese name in the catalogue, where it lists more quantities than the column is. */
  fileName: string;
  fileNameEn: string;
  /** Where a column that goes in by design stands today; null for one that does not go in. */
  now: InputNow | null;
  /** Columns of this item that their coverage takes out. */
  gone: string[];
  /** Why this round does not use it, in Chinese and English. */
  whyZh: string;
  whyEn: string;
  /** The code of the programme the second list takes its formulas from. */
  code: string;
  /** Chinese and English: what goes in instead of a measure that does not. */
  instead: string[];
  /** What a column that is a mean is a mean of, in the words of the code. */
  daily: string;
}
export type TableState = "checked" | "built" | "cutChecked" | "verifying" | "cannotRead" | "unchecked" | "failed" | "otherVersion" | "unreadable" | "awaitingGates" | "building" | "absent" | "noticesFail";
export type InputNow = "in" | "coverage" | "unchecked" | "waiting" | "verifying" | "out" | "unknown";
export interface InputTable {
  id: string;
  path: string;
  state: TableState;
  /** The last day the table holds, as its manifest says. */
  through: string | null;
  /** Columns that its gates take out, and years of reports they leave out. */
  dropped: string[];
  leftOutYears: string[];
  columns: number | null;
  least: number | null;
  newer: "" | "building" | "failed";
  proofDays: number | null;
  proofFactors: number | null;
  sameBuild: boolean;
  /** The condition of the daily panel that does not hold: certificate, manifest, build, hash or file. */
  unmet: string;
  /** Measures of the table that take part and are counted apart from the items. */
  aside: number;
  passedItems: number | null;
}
/** An estimate with its 95% interval, in points a year. */
export interface Interval { id: string; point: number; low: number; high: number }

/** The one real test of the hybrid model, from its published run. Nothing here is computed by the page. */
export type ModelResult =
  | { state: "unreadable"; sourcePath: string }
  | {
    state: "published";
    verdict: string;
    inconclusive: boolean;
    excess: { point: number; low: number; high: number };
    measure: string | null;
    /** The smallest difference the registration calls worth having. */
    least: number;
    conditions: Array<{ id: string; label: string; passed: boolean | null; measured: string | null }>;
    /** The registered goal condition, beside the fourteen. */
    /** The correction for the price steps on which two sources differ; null while that check is still open. */
    priceSteps: null | { state: "unreadable" } | { state: "checked"; correction: number | null; worse: "EFFECTIVE" | "CANNOT TELL" | "CLOSED (this configuration)" | null };
    /** The study's own difference of the two yearly growth rates, in points. */
    growthGap: number | null;
    model: { growth: number | null; fall: number | null };
    comparison: { growth: number | null; fall: number | null };
    worstYear: { value: number | null; passed: boolean | null };
    limitsKept: boolean | null | "not recorded";
    earlier: Array<{ title: string; said: string }> | null;
    lessNewestRound: Interval | null;
    goal: { label: string; passed: boolean | null; measured: string | null } | null;
    /** The main model less the model without a part; the order is fixed. */
    contributions: Interval[];
    lessFirstRound: Interval | null;
    /** null while it is not computed. */
    whereFrom: null | { state: "unreadable"; sourcePath: string } | {
      state: "published"; sourcePath: string; left: Interval; explained: number;
      main: string | null;
      /** The book leaned against that style: it gained from the opposite side. */
      against: boolean;
      styles: Array<{ id: string; explains: number; slopeLow: number; slopeHigh: number }>; size: Interval[]; shares: { small: number; middle: number; large: number };
    };
    standing: ResultStanding;
    standingReasons: string[];
    trustClass: string;
    start: string | null;
    end: string | null;
    backtestId: string;
    sourcePath: string;
  };

export interface ModelInputs {
  count: (Record<InputNow | "designed", number>) | null;
  items: InputItem[];
  /** By group, A to F. `columns` is null where a table that names them is missing. */
  groups: Record<string, { columns: number | null; taking: number | null; unchecked?: number; verifying?: number; tables: InputTable[] }>;
  /** Tables done and not yet done, and whether the model's program and its settings are in this checkout. */
  progress: { noticeOut: number; unused: number; ready: number; sampled: number; open: number; program: boolean; settings: boolean; verifying?: number };
  /** Words for things that are in neither list, and what to answer. */
  absent: Array<{ words: string; zh: string; en: string }>;
  blindFrom: string | null;
  sources: { catalogue: string; own: string; library: string };
}

export interface Sentence { zh: string; en: string }
export type Learner = "ridge" | "trees" | "small" | "gru";

/** One listed stock: its score and places among the scored stocks of that evening, never a price or a return. */
export interface ListedStock {
  symbol: string;
  name: string | null;
  industry: string | null;
  sizeThird: "small" | "middle" | "large" | null;
  /** null, as the score and the ranks: a kept stock, which was not chosen by its score. */
  place: number | null;
  score: number | null;
  /** From -0.5, the lowest of the scored stocks, to 0.5. */
  ranks: Record<Learner, number> | null;
  /** Not on the list before this one. */
  isNew: boolean;
  /** Why a stock of the last list stands on this one although it was not chosen: its ex-rights step is not settled. */
  kept: Sentence | null;
}

export type EveningState = "waiting" | "collecting" | "refused" | "noList" | "kept" | "listed" | "stopped" | "halted" | "missing" | "torn" | "stale";

export interface EveningList {
  /** noResult: the registered test has no published result to show a list under, so the server sends nothing of any evening. */
  state: "none" | "listed" | "unreadable" | "noResult";
  broken: "ledger" | "hash" | "files" | null;
  /** The days that have a list, the newest first. */
  days: string[];
  /** The days whose list is void, the newest first: not one stock of them is sent. */
  void: string[];
  /** The void day that was asked for by its address: `list` is then the last one before it that is not void. */
  voided: { day: string; /** null: void because the second computation did not come in time. */ why: Sentence | null; /** False: the evening had no list anyway. */ hadList: boolean } | null;
  /** Every evening after the newest list that stands, the newest first, and what became of it: made void, no list within the limits,
   * ended without one (`why` is the command's), or passed with nothing written of it. */
  since: Array<{ day: string; what: "void" | "once" | "kept" | "none" | "unrecorded"; why: Sentence[]; hadList: boolean }>;
  /** holds: the files of that evening are those its record names. */
  newest: { day: string; verdict: "list" | "once" | "kept" | "void"; holds: boolean } | null;
  list: null | {
    day: string;
    before: string | null;
    lastTraining: string;
    said: Sentence[];
    marks: Sentence[];
    told: Sentence[];
    scored: number | null;
    rows: ListedStock[];
  };
  status: { state: EveningState; day: string | null; listDay: boolean; step: Sentence | null; why: Sentence[]; nextTry: string | null; nextListDay: string | null; at: string | null };
  nextListDay: string | null;
  calendar: "ok" | "ends" | "unreadable";
  sourcePath: string;
}

export interface Contribution { learner: Learner; groupId: string; contribution: number }
