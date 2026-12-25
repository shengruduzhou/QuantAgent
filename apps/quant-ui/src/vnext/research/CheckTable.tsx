import type { RunGate } from "../../api/types";
import { DataTable } from "../workbench/DataTable";
import { t } from "../../i18n";

/** A check nobody asked for, or nobody measured, has not passed. */
export const OUTCOME: Record<RunGate["outcome"], { label: string; tone?: "success" | "danger" | "warning" }> = {
  passed: { label: t("通过"), tone: "success" },
  failed: { label: t("未通过"), tone: "danger" },
  unmeasured: { label: t("没有测量"), tone: "warning" },
  not_required: { label: t("未评估") },
};

/** Every check a result was put through: what was measured, what was asked, and the outcome. */
export function CheckTable({ title, acceptance }: {
  title: string;
  acceptance: { passedCount: number; totalCount: number; gates: RunGate[] };
}): JSX.Element {
  return (
    <section className="atlas-surface" aria-label={title}>
      <header className="atlas-surface-header"><h2>{title}</h2><small>{t("{0} / {1} 通过", acceptance.passedCount, acceptance.totalCount)}</small></header>
      <DataTable
        label={title} rows={acceptance.gates} rowKey={({ name }) => name}
        columns={[
          { header: t("检查"), cell: ({ label }) => label },
          { header: t("结果"), short: true, cell: ({ outcome }) => <span className="atlas-chip" data-tone={OUTCOME[outcome].tone}>{OUTCOME[outcome].label}</span> },
          { header: t("实测"), cell: ({ outcome, measured }) => (outcome === "not_required" ? "" : measured) },
          { header: t("要求"), cell: ({ requirement }) => requirement },
        ]}
      />
    </section>
  );
}
