import type { Tone } from "../operations/labels";
import { t } from "../../i18n";

export interface Unknown { status: "unknown"; reason: string; sourcePath: string }

/** One registered condition of the first read, with what was measured, and who does what next while it is open. */
export interface Condition { id: string; label: string; state: "met" | "unmet" | "unknown"; value: string | null; who: string | null; todo: string | null; raw: string | null }

export interface BlindTest {
  status: "ready";
  /** When the registry was written: every evening of a weekday, for the days up to then. */
  recordedAt: string | null;
  /** A run the pipeline finished after that; the registry does not hold it yet. */
  laterRun: string | null;
  /** The seven-day operating test. `decision` is null when there is no usable one, and `reason` says why. */
  certificate: { decision: string | null; reason: string | null; dates: string[] | null; sourcePath: string };
  validDays: number | null;
  requiredDays: number | null;
  /** Trading days on record; null where the calendar cannot be read. */
  recordedSessions: number | null;
  lastValidDate: string | null;
  /** The last recorded day, when it did not count. */
  lastFailedDay: { date: string; reason: string } | null;
  ledgerChainValid: boolean | null;
  ledgerRecords: number | null;
  scoringCertificatePasses: boolean | null;
  /** null when the record carries no access audit; that is not "0 accesses". */
  nonRoutineAccesses: number | null;
  /** Ledger lines nobody can read: any of them may have recorded an early unblinding. */
  possibleAccesses: number | null;
  firstRead: { requiredSessions: number | null; sessions: number | null; since: string; conditions: Condition[]; checkedAt: string | null; sourcePath: string };
  sourcePath: string;
}

export interface ResearchDataset {
  status: "ready";
  certificate: string | null;
  generatedAt: string | null;
  rows: number | null;
  symbols: number | null;
  dateRange: [string, string] | null;
  checks: number;
  failedChecks: string[];
  trainingPermitted: boolean;
  researchClaimsPermitted: boolean;
  stUncoveredExchanges: string[] | null;
  sourcePath: string;
}

export interface GovernanceStatus {
  blindTest: BlindTest | Unknown;
  dataset: ResearchDataset | Unknown;
}

/** Whether the daily records are still the ones that were written (a chain of hashes says so). */
export function recordState(valid: boolean | null | undefined): { label: string; tone: Tone } {
  if (valid == null) return { label: t("未知"), tone: "warning" };
  return valid ? { label: t("没有被改动"), tone: "success" } : { label: t("被改动过"), tone: "danger" };
}

/** Why the last day on record does not count as one on which everything worked, and what came after it. */
export function whyNotCounted({ lastFailedDay, laterRun }: BlindTest): string | null {
  const missed = lastFailedDay ? t("{0} 不算正常日，当时{1}。", lastFailedDay.date, lastFailedDay.reason) : "";
  const later = laterRun ? t("{0} 的运行在这之后，还没有登记。", laterRun) : "";
  return [missed, later].filter(Boolean).join(" ") || null;
}

/** How far the test is from its first read. Unknown conditions are counted, never left out. */
export function firstReadLine(conditions: Condition[]): string {
  const count = (state: Condition["state"]): number => conditions.filter((condition) => condition.state === state).length;
  const unmet = count("unmet"), unknown = count("unknown");
  if (!conditions.length) return t("不知道能不能揭盲：读不到盲测记录。");
  if (unmet && unknown) return t("还不能揭盲：{0} 个条件没有满足，{1} 个不知道。", unmet, unknown);
  if (unmet) return t("还不能揭盲：{0} 个条件没有满足。", unmet);
  if (unknown) return t("不知道能不能揭盲：{0} 个条件不知道。", unknown);
  return t("文件能证明的条件都已满足。其余条件由人核对，揭盲之前先登记。");
}
