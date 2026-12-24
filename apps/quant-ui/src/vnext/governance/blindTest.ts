import type { Tone } from "../operations/labels";
import { t } from "../../i18n";

export interface Unknown { status: "unknown"; reason: string; sourcePath: string }

export interface BlindTest {
  status: "ready";
  recordedAt: string | null;
  /** The seven-day operating test. `decision` is null when there is no usable one, and `reason` says why. */
  certificate: { decision: string | null; reason: string | null; dates: string[] | null; sourcePath: string };
  validDays: number | null;
  requiredDays: number | null;
  recordedDays: number | null;
  lastValidDate: string | null;
  /** The last recorded day, when it did not count. */
  lastFailedDay: { date: string; reasons: string[] } | null;
  ledgerChainValid: boolean | null;
  ledgerRecords: number | null;
  scoringCertificatePasses: boolean | null;
  /** null when the record carries no access audit; that is not "0 accesses". */
  nonRoutineAccesses: number | null;
  /** Ledger lines nobody can read: any of them may have recorded an early unblinding. */
  possibleAccesses: number | null;
  /** `refusals` is null when no current health record says which conditions are open. */
  firstRead: { requiredSessions: number | null; sessions: number | null; since: string; refusals: Array<{ text: string; raw: string }> | null; checkedAt: string | null; sourcePath: string };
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

/** Why the last day does not count towards the operating test; null when it does. */
export function whyNotCounted({ lastFailedDay }: BlindTest): string | null {
  return lastFailedDay ? t("{0} 不算正常日：{1}。每日更新恢复后，正常日继续累计。", lastFailedDay.date, lastFailedDay.reasons.join(t("，"))) : null;
}
