import type { ReactNode } from "react";
import { Prohibit } from "@phosphor-icons/react";
import type { IndexState, ResultStanding, StandingFields } from "../../api/types";
import { beijingTime } from "../../utils/format";
import { DataTable } from "../workbench/DataTable";
import { gap, t, tx } from "../../i18n";

/**
 * The one rendering of a result's standing. Withdrawn is a danger state because
 * its numbers are wrong; a failed pre-registration is an ordinary conclusion.
 */
interface Judgement { label: string; tone: "danger" | "success" | "neutral" | "warning" | "control" }

export const STANDING: Record<ResultStanding, Judgement> = {
  withdrawn: { label: t("作废"), tone: "danger" },
  failed: { label: t("未通过"), tone: "neutral" },
  effective: { label: t("有效，但没有全部达标"), tone: "warning" },
  passed: { label: t("通过"), tone: "success" },
  unverified: { label: t("未裁决"), tone: "warning" },
  control: { label: t("对照"), tone: "control" },
};

type Judged = Partial<StandingFields> & Pick<StandingFields, "standing"> & { preregistration?: { inconclusive?: boolean } | null };

/** A test that missed its standard while its interval holds 0 has not shown that there is nothing. */
export const INCONCLUSIVE = { label: t("未通过，无法判定"), tone: "warning" } as const;

export function judgement(result: Judged): Judgement {
  return result.standing === "failed" && result.preregistration?.inconclusive ? INCONCLUSIVE : STANDING[result.standing];
}

/** Each reason a sentence of its own. */
export function sentences(reasons: string[]): string {
  return reasons.map((reason) => t("{0}。", reason)).join(gap);
}

export function StandingChip({ result }: { result: Judged }): JSX.Element {
  const { label, tone } = judgement(result);
  return <span className="atlas-chip" data-tone={tone === "neutral" ? undefined : tone} title={result.standingReasons && sentences(result.standingReasons)}>{result.standing === "withdrawn" ? <Prohibit size={11} weight="bold" aria-hidden="true" /> : null}{label}</span>;
}

/** Shown above any view whose subject is withdrawn; its figures are struck through. */
export function WithdrawnNotice({ result, action }: { result: StandingFields | undefined; action?: ReactNode }): JSX.Element | null {
  if (result?.standing !== "withdrawn") return null;
  return (
    <div className="withdrawn-notice" role="note">
      <Prohibit size={18} weight="bold" aria-hidden="true" />
      <p>{tx("{0}{1}保留它只为审计。", <strong>{t("作废，数字不能引用。")}</strong>, sentences(result.standingReasons))}</p>
      {action}
    </div>
  );
}

export function countByStanding(results: StandingFields[]): Record<ResultStanding, number> {
  const counts = { withdrawn: 0, failed: 0, effective: 0, passed: 0, unverified: 0, control: 0 };
  for (const result of results) counts[result.standing] += 1;
  return counts;
}

/** Why a list of results, and every count of it, is not the last word; null when it is. */
export function unfinished(index?: Partial<IndexState>): string | null {
  if (index?.refreshing) return t("正在重新读取结果文件，可能还缺最新的结果。");
  return index?.refreshFailed ? t("上一次重新读取结果文件失败，这里停在 {0}，可能缺最新的结果。", beijingTime(index.indexedAt) ?? t("时间未知")) : null;
}

/** Why results are void, the most frequent reason first. */
export function WithdrawnReasons({ results }: { results: StandingFields[] }): JSX.Element {
  const withdrawn = results.filter(({ standing }) => standing === "withdrawn");
  const counts = new Map<string, number>();
  for (const reason of withdrawn.flatMap(({ standingReasons }) => standingReasons)) counts.set(reason, (counts.get(reason) ?? 0) + 1);
  return (
    <section className="atlas-surface" aria-label={t("作废的原因")}>
      <header className="atlas-surface-header"><h2>{t("作废的原因")}</h2><small>{t("共 {0} 个作废，一个可以有几条原因", withdrawn.length)}</small></header>
      <DataTable
        label={t("作废的原因")} rows={[...counts].sort((left, right) => right[1] - left[1])} rowKey={([reason]) => reason} cards={false}
        columns={[{ header: t("原因"), cell: ([reason]) => reason }, { header: t("个数"), numeric: true, cell: ([, count]) => count }]}
      />
    </section>
  );
}

/** Withdrawn results stay reachable, but only when asked for. */
export function WithdrawnToggle({ count, shown, onChange }: { count: number; shown: boolean; onChange: (shown: boolean) => void }): JSX.Element | null {
  if (!count) return null;
  return <button type="button" className="atlas-action" aria-pressed={shown} onClick={() => onChange(!shown)}>{t("{0}作废 {1}", shown ? t("隐藏") : t("显示"), count)}</button>;
}
