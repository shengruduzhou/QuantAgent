import type { ReactNode } from "react";
import { Prohibit } from "@phosphor-icons/react";
import type { ResultStanding, StandingFields } from "../../api/types";

/**
 * The one rendering of a result's standing. Withdrawn is a danger state because
 * its numbers are wrong; a failed pre-registration is an ordinary conclusion.
 */
export const STANDING: Record<ResultStanding, { label: string; tone: "danger" | "success" | "neutral" | "warning" }> = {
  withdrawn: { label: "作废", tone: "danger" },
  failed: { label: "未通过", tone: "neutral" },
  passed: { label: "通过", tone: "success" },
  unverified: { label: "未裁决", tone: "warning" },
};

export function StandingChip({ result }: { result: Partial<StandingFields> & Pick<StandingFields, "standing"> }): JSX.Element {
  const { label, tone } = STANDING[result.standing];
  return <span className="atlas-chip" data-tone={tone === "neutral" ? undefined : tone} title={result.standingReasons?.join("；")}>{result.standing === "withdrawn" ? <Prohibit size={11} weight="bold" aria-hidden="true" /> : null}{label}</span>;
}

/** Shown above any view whose subject is withdrawn; its figures are struck through. */
export function WithdrawnNotice({ result, action }: { result: StandingFields | undefined; action?: ReactNode }): JSX.Element | null {
  if (result?.standing !== "withdrawn") return null;
  return (
    <div className="withdrawn-notice" role="note">
      <Prohibit size={18} weight="bold" aria-hidden="true" />
      <p><strong>作废，数字不能引用。</strong>{result.standingReasons.join("；")}。保留它只为审计。</p>
      {action}
    </div>
  );
}

export function countByStanding(results: StandingFields[]): Record<ResultStanding, number> {
  const counts = { withdrawn: 0, failed: 0, passed: 0, unverified: 0 };
  for (const result of results) counts[result.standing] += 1;
  return counts;
}

/** Withdrawn results stay reachable, but only when asked for. */
export function WithdrawnToggle({ count, shown, onChange }: { count: number; shown: boolean; onChange: (shown: boolean) => void }): JSX.Element | null {
  if (!count) return null;
  return <button type="button" className="atlas-action" aria-pressed={shown} onClick={() => onChange(!shown)}>{shown ? "隐藏" : "显示"}作废 {count}</button>;
}
