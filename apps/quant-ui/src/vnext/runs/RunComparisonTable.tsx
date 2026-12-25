import type { RunComparison } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { beijingTime, formatNumber, formatPercent } from "../../utils/format";
import { OUTCOME } from "../research/CheckTable";
import { StandingChip } from "../research/standing";
import { DataTable } from "../workbench/DataTable";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { t } from "../../i18n";

/** The API refuses more: a wider table invites picking a winner out of noise. */
export const COMPARISON_LIMIT = 4;

type Metric = RunComparison["metrics"][number];

function display(value: number | null, unit: Metric["unit"]): string {
  if (value === null) return t("没有产出");
  if (unit === "percent") return formatPercent(value);
  return formatNumber(value, unit === "count" ? 0 : 3);
}

export function RunComparisonTable({ runIds, onClear }: { runIds: string[]; onClear: () => void }): JSX.Element {
  const query = useApi<RunComparison>(["strategy-run-comparison"], "/strategies/runs/compare", { runs: runIds.join(",") });
  const data = query.data?.data;
  if (!data) return <StateView state={query.isPending ? "loading" : "error"} title={query.isPending ? undefined : t("读不到对比")} detail={query.error?.message ?? t("正在对齐所选的运行。")} />;
  const usable = data.runs.filter((run) => run.standing !== "withdrawn").length;
  return (
    <section className="atlas-surface" aria-label={t("运行对比")}>
      <header className="atlas-surface-header"><h2>{t("对比 {0} 次运行", data.runs.length)}</h2><button type="button" className="atlas-action" onClick={onClear}>{t("清空")}</button></header>
      {data.differences.length ? <TruthNotice tone="warning">{t("{0}不同，数字不能直接比较，所以不标出谁更好。", data.differences.join(t("、")))}</TruthNotice>
        : usable < 2 ? <TruthNotice tone="warning">{t("可用的运行不足两个，所以不标出谁更好。")}</TruthNotice> : null}
      <DataTable
        label={t("运行对比")} rows={data.metrics} rowKey={({ key }) => key} note={({ group }) => group} cards={false}
        columns={[
          { header: t("指标"), cell: ({ label }) => label },
          ...data.runs.map((run, index) => ({
            header: <>{run.strategyName} <StandingChip result={run} /><small>{beijingTime(run.createdAt)}</small></>,
            numeric: true,
            cell: ({ values, unit, bestIndex }: Metric) => (
              <span data-withdrawn={run.standing === "withdrawn"}><span className="atlas-figure">{display(values[index], unit)}</span>{bestIndex === index ? <small>{t("较好")}</small> : null}</span>
            ),
          })),
        ]}
      />
      {data.gates.length ? (
        <details>
          <summary>{t("逐条验收检查（{0} 项）", data.gates.length)}</summary>
          <DataTable
            label={t("逐条验收检查")} rows={data.gates} rowKey={({ name }) => name} cards={false}
            columns={[
              { header: t("检查"), cell: ({ label }) => label },
              ...data.runs.map((run, index) => ({
                header: run.strategyName,
                cell: ({ values }: RunComparison["gates"][number]) => {
                  const value = values[index];
                  return <>{value ? OUTCOME[value.outcome].label : t("没有记录")}{value?.outcome === "failed" ? <small>{t("实测 {0}，要求{1}", value.measured, value.requirement)}</small> : null}</>;
                },
              })),
            ]}
          />
        </details>
      ) : null}
    </section>
  );
}
