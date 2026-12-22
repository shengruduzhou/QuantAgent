export type DataStatus = "ready" | "partial" | "empty" | "error" | "stale" | "unavailable";
export type ArtifactTrustClass = "production_ready" | "paper_only" | "research_only" | "contaminated" | "unclassified";
export type ArtifactValidationStatus = "verified" | "declared" | "unverified" | "invalid";
export type ArtifactFreshnessStatus = "current" | "stale" | "unknown";

export interface DataIssue {
  code: string;
  message: string;
  path?: string | null;
  recoverable?: boolean;
}

export interface ApiResponse<T> {
  status: DataStatus;
  data: T;
  issues: DataIssue[];
  provenance?: Record<string, unknown>;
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

export interface RuntimeArtifact {
  id: string;
  kind: string;
  name: string;
  path: string;
  extension: string;
  sizeBytes: number;
  modifiedAt: string;
  status: DataStatus;
  parser?: string | null;
  runId?: string | null;
  horizon?: string | null;
  rows?: number | null;
  dateStart?: string | null;
  dateEnd?: string | null;
  /** Files this entry stands for: a directory of shards is one artifact. */
  fileCount?: number;
  schemaVersion?: string | null;
  trustClass: ArtifactTrustClass;
  validationStatus: ArtifactValidationStatus;
  freshnessStatus: ArtifactFreshnessStatus;
  staleReason?: string | null;
  sourceTime?: string | null;
  manifestPath?: string | null;
  contentHash?: string | null;
  declaredKind?: string | null;
  kindSource?: "manifest" | "path_heuristic";
  runIdSource?: "manifest" | "path_heuristic" | null;
  producer?: string | null;
  qualityStatus?: string | null;
  dataAsOf?: string | null;
  upstreamPaths: string[];
  capabilities: string[];
  issues: DataIssue[];
}

export interface RuntimeRunSummary {
  id: string;
  artifactCount: number;
  totalSizeBytes: number;
  kinds: string[];
  trustClasses: ArtifactTrustClass[];
  validationStatuses: ArtifactValidationStatus[];
  capabilities: string[];
  issueCount: number;
  latestModifiedAt: string;
  dateStart?: string | null;
  dateEnd?: string | null;
}

export interface RuntimeCatalogSummary {
  artifactCount: number;
  totalSizeBytes: number;
  byKind: Record<string, number>;
  byTrust: Record<string, number>;
  byValidation: Record<string, number>;
  byFreshness: Record<string, number>;
  byCapability: Record<string, number>;
  byStatus: Record<string, number>;
  runCount: number;
  manifestCoverage: number;
  indexedAt: string;
}

export interface RuntimeCatalog {
  summary: RuntimeCatalogSummary;
  runs: RuntimeRunSummary[];
  roots: string[];
}

export interface RuntimeLineage {
  artifact: RuntimeArtifact;
  upstream: Array<{ reference: string; artifact?: RuntimeArtifact | null }>;
  downstream: RuntimeArtifact[];
  status: "complete" | "partial" | "undeclared";
  issues: DataIssue[];
}


export interface DataProvider {
  id: string;
  label: string;
  module: string | null;
  commandId: string | null;
  assetClasses: string[];
  intervals: string[];
  operations: string[];
  requires: string[];
  note: string;
  installed: boolean;
  configured: boolean;
  status: "ready" | "partial" | "needs_configuration" | "unavailable";
  missingRequirements: string[];
  optionalRequirements?: string[];
  missingOptionalRequirements?: string[];
}

export interface DataManagerOverview {
  providers: DataProvider[];
  constraints: string[];
  jobEndpoint: string;
  coverageEndpoint: string;
  quarantineEndpoint: string;
  supportsCancellation: boolean;
  runtimeRoot: string;
  serverPaths: { quarantine: string; imports: string; exports: string };
}

export interface QuarantineFile {
  path: string;
  name: string;
  format: string;
  sizeBytes: number;
  modifiedAt: string;
}

export interface DataCoverage {
  path: string;
  format: string;
  sizeBytes: number;
  columns: string[];
  rows: number;
  scannedKeyRows: number;
  symbolCount: number;
  dateCount: number;
  dateStart: string | null;
  dateEnd: string | null;
  duplicateKeys: number;
  duplicateMode: "exact" | "within_batch";
  missingBusinessDayCandidates: string[];
  missingBusinessDayCount: number;
  warnings: string[];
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
}

export interface JobValidation {
  valid: boolean;
  type: string;
  commandId: string;
  entrypoint: string;
  outputPaths: string[];
  warnings: string[];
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
  outcome: "accepted" | "not_accepted" | "rejected" | "incomplete" | "no_evidence";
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
  status: "complete" | "rejected" | "partial" | "empty" | "absent";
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
    name: string;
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
export type ResultStanding = "withdrawn" | "failed" | "passed" | "unverified";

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
  sourcePath: string;
}

export interface BacktestSummary extends StandingFields {
  id: string;
  name: string;
  startDate: string | null;
  endDate: string | null;
  namesHeld: number | null;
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
  validationStatus: ArtifactValidationStatus;
  manifestPath: string | null;
  capabilities: { equity: boolean; trades: boolean };
  timingSemantics: string;
  timingCanonical: boolean;
  /** Quarantined holdout windows the evaluation window overlaps. */
  quarantineOverlap: string[];
  /** The pre-registered experiment that judged this run, when there is one. */
  preregistration: Preregistration | null;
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

export interface Factor {
  name: string;
  /** A second name the training pipeline uses for the same formula. */
  alias: string | null;
  family: string;
  description: string | null;
  codeLocation: string | null;
  state: FactorState;
  /** Why it could not be computed. */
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

export interface CleanupCandidate {
  id: string;
  category: string;
  label: string;
  reason: string;
  paths: string[];
  sizeBytes: number;
  itemCount: number;
  modifiedAt?: string | null;
  safeDefault: boolean;
  requiresExplicit: boolean;
}

export interface RuntimeCleanupAnalysis {
  runtimeSizeBytes: number;
  candidateSizeBytes: number;
  safeDefaultSizeBytes: number;
  candidates: CleanupCandidate[];
  protected: string[];
}

export interface CleanupResult {
  generatedAt: string;
  deleted: Array<{
    id: string;
    label: string;
    items: Array<{ path: string; sizeBytes: number }>;
    sizeBytes: number;
  }>;
  errors: Array<{ path: string; message: string }>;
  freedBytes: number;
  auditPath: string;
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
