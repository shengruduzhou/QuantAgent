import type { RunComparison, RunGate } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatNumber, formatPercent } from "../../utils/format";
import { StandingChip } from "../research/standing";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { ScrollTable } from "../workbench/parts";

/** A check nobody asked for, or nobody measured, has not passed. */
export const OUTCOME: Record<RunGate["outcome"], { label: string; tone?: "success" | "danger" | "warning" }> = {
  passed: { label: "通过", tone: "success" },
  failed: { label: "未通过", tone: "danger" },
  unmeasured: { label: "没有测量", tone: "warning" },
  not_required: { label: "未评估" },
};

/** The API refuses more: a wider table invites picking a winner out of noise. */
export const COMPARISON_LIMIT = 4;

type Metric = RunComparison["metrics"][number];

function display(value: number | null, unit: Metric["unit"]): string {
  if (value === null) return "没有产出";
  if (unit === "percent") return formatPercent(value);
  return formatNumber(value, unit === "count" ? 0 : 3);
}

export function RunComparisonTable({ runIds, onClear }: { runIds: string[]; onClear: () => void }): JSX.Element {
  const query = useApi<RunComparison>(["strategy-run-comparison"], "/strategies/runs/compare", { runs: runIds.join(",") });
  const data = query.data?.data;
  if (!data) return <StateView state={query.isPending ? "loading" : "error"} title={query.isPending ? undefined : "读不到对比"} detail={query.error?.message ?? "正在对齐所选的运行。"} />;
  const usable = data.runs.filter((run) => run.standing !== "withdrawn").length;
  return (
    <section className="atlas-surface" aria-label="运行对比">
      <header className="atlas-surface-header"><h3>对比 {data.runs.length} 次运行</h3><button type="button" className="atlas-action" onClick={onClear}>清空</button></header>
      {data.differences.length ? <TruthNotice tone="warning">{data.differences.join("、")}不同，数字不能直接比较，所以不标出谁更好。</TruthNotice>
        : usable < 2 ? <TruthNotice tone="warning">可用的运行不足两个，所以不标出谁更好。</TruthNotice> : null}
      <ScrollTable label="运行对比">
        <thead>
          <tr><th scope="col">指标</th>{data.runs.map((run) => <th scope="col" className="num" key={run.runId}>{run.strategyName} <StandingChip result={run} /><small>{chinaTime(run.createdAt)}</small></th>)}</tr>
        </thead>
        <tbody>
          {data.metrics.map((metric) => (
            <tr key={metric.key}>
              <th scope="row">{metric.label}<small>{metric.group}</small></th>
              {metric.values.map((value, index) => (
                <td className="num" key={data.runs[index].runId} data-withdrawn={data.runs[index].standing === "withdrawn"}>
                  <span className="atlas-figure">{display(value, metric.unit)}</span>{metric.bestIndex === index ? <small>较好</small> : null}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </ScrollTable>
      {data.gates.length ? (
        <details>
          <summary>逐条验收检查（{data.gates.length} 项）</summary>
          <ScrollTable label="逐条验收检查">
            <thead><tr><th scope="col">检查</th>{data.runs.map((run) => <th scope="col" key={run.runId}>{run.strategyName}</th>)}</tr></thead>
            <tbody>
              {data.gates.map((gate) => (
                <tr key={gate.name}>
                  <th scope="row">{gate.label}</th>
                  {gate.values.map((value, index) => <td key={data.runs[index].runId}>{value ? OUTCOME[value.outcome].label : "没有记录"}{value?.outcome === "failed" ? <small>实测 {value.measured}，要求{value.requirement}</small> : null}</td>)}
                </tr>
              ))}
            </tbody>
          </ScrollTable>
        </details>
      ) : null}
    </section>
  );
}
