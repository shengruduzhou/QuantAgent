/** `GET /api/operations/health`, produced by services/operations_health.py. */

export type PipelineStatus = "failed" | "unknown" | "degraded" | "healthy";
export type StageState = "ok" | "partial" | "incomplete" | "blocked" | "failed" | "unknown";
export type DatasetStatus = "current" | "late" | "stale" | "snapshot" | "unknown";
export type DeadlineStatus = "ok" | "soon" | "urgent" | "expired" | "unknown";

export interface BlockingSymbol {
  symbol: string;
  reason: string | null;
  sessions: number | null;
  first: string | null;
  last: string | null;
}

export interface HealthFinding {
  id: string;
  label: string;
  state: "warning" | "failed";
  since: string;
  /** Trading days since then; null where the calendar does not reach. */
  sessions: number | null;
  details: Array<{ text: string; raw: string }>;
  /** What the reader has to do, or that there is nothing to do. */
  todo: string;
}

/** The daily healthcheck's own record, minus what the latest run already states. */
export interface Healthcheck {
  status: "ok" | "warning" | "failed" | "unknown";
  reason: string | null;
  generatedAt: string | null;
  lastWithoutFailures: string | null;
  /** Without the ones that only repeat what the stages of the run say. */
  checks: number;
  findings: HealthFinding[];
  /** The names of the checks without a finding: passed, or repeating the stages of the run, or out of date. */
  passed: string[];
  statedAbove: string[];
  /** Did not pass, but judged a run that has been followed by another one since. */
  runAgainSince: string[];
  sourcePath: string;
}

export interface PipelineHealth {
  status: PipelineStatus;
  reason: string;
  /** What the reader has to do, or that there is nothing to do; null when all is well. */
  todo: string | null;
  expectedRunDate: string | null;
  runbook: string;
  sourcePath: string | null;
  latestRun: {
    runDate: string;
    recordedAt: string | null;
    completed: boolean;
    stages: Array<{ id: string; label: string; state: StageState; raw: string | null }>;
  } | null;
  outage: { since: string; sessions: number | null; unreadableRuns: number; lastCompletedRun: string | null } | null;
  cause: {
    code: string;
    stage: string;
    summary: string;
    detail: string | null;
    since: string;
    sessions: number | null;
    blocking: BlockingSymbol[];
    todo: string;
    /** The steps in full, and the page where they are taken. */
    action: string;
    path: string | null;
  } | null;
  healthcheck: Healthcheck;
}

export interface DatasetHealth {
  id: string;
  label: string;
  feeds: string;
  cadence: "daily" | "reference" | "snapshot";
  /** Which script refreshes it, and when. */
  updatedBy: string;
  /** What a person has to run, ready to paste; null when there is nothing to do by hand. */
  command: string | null;
  /** The checks of the healthcheck that judge these rows, by their ids. */
  checks: string[];
  /** The first day the daily scoring reads of a table that goes back further. */
  scoredFrom: string | null;
  coveredThrough: string | null;
  sessionsBehind: number | null;
  sourcePath: string | null;
  status: DatasetStatus;
  /** Null when there is nothing to add to the status. */
  detail: string | null;
}

/** Up to which session the closing prices reach. The home page, the stock charts and the paper account read the closing snapshots too. */
export interface Prices {
  /** The newest session that one of the two has. */
  through: string | null;
  /** The table of daily prices, which the factors and the blinded test read. */
  panel: string | null;
  snapshot: string | null;
  /** The day at whose noon the table gets that session too; null when it has it. */
  panelDueOn: string | null;
}

export interface Deadline {
  id: string;
  label: string;
  consequence: string;
  action: string;
  sourcePath: string | null;
  status: DeadlineStatus;
  date: string | null;
  daysLeft: number | null;
  sessionsLeft: number | null;
}

export interface OperationsHealth {
  generatedAt: string;
  pipeline: PipelineHealth;
  datasets: DatasetHealth[];
  prices: Prices;
  deadlines: Deadline[];
}
