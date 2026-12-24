import type { RunGate } from "../../api/types";
import { ScrollTable } from "../workbench/parts";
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
      <ScrollTable label={title}>
        <thead><tr><th scope="col">{t("检查")}</th><th scope="col">{t("实测")}</th><th scope="col">{t("要求")}</th><th scope="col">{t("结果")}</th></tr></thead>
        <tbody>
          {acceptance.gates.map((gate) => (
            <tr key={gate.name}>
              <th scope="row">{gate.label}</th>
              <td>{gate.outcome === "not_required" ? "" : gate.measured}</td>
              <td>{gate.requirement}</td>
              <td><span className="atlas-chip" data-tone={OUTCOME[gate.outcome].tone}>{OUTCOME[gate.outcome].label}</span></td>
            </tr>
          ))}
        </tbody>
      </ScrollTable>
    </section>
  );
}
