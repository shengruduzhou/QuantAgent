import { StateView } from "../../components/StateView";
import { useOperationsHealth } from "../../hooks/useOperationsHealth";
import type { DatasetHealth } from "../../api/operations";
import { DatasetFreshness, worstFirst } from "../dashboard/DataTimeliness";
import { DATASET } from "../operations/labels";
import { Fact } from "../workbench/parts";
import { Coverage } from "./Coverage";

function DatasetDetail({ dataset }: { dataset: DatasetHealth }): JSX.Element {
  const { sourcePath: path, status, detail } = dataset;
  const state = DATASET[status];
  return (
    <aside className="atlas-surface" aria-label="选中的数据集">
      <header className="atlas-surface-header"><h3>{dataset.label}</h3><span className="ops-state" data-tone={state.tone}>{state.label}</span></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts">
          <Fact label="用于">{dataset.feeds}</Fact>
          <Fact label={dataset.cadence === "reference" ? "刷新于" : "覆盖到"}>{dataset.coveredThrough ?? "未知"}{detail ? <small>{detail}</small> : null}</Fact>
          <Fact label="更新">{dataset.updatedBy}</Fact>
          <Fact label="文件">{path ? <code>{path}</code> : "没有找到"}</Fact>
        </dl>
        {path?.endsWith(".parquet") ? <Coverage key={path} path={path} dateColumn="trade_date" symbolColumn="symbol" /> : null}
      </div>
    </aside>
  );
}

/** Every dataset the pipeline and research depend on: how current it is and who refreshes it. */
export function DatasetsView({ requested }: { requested: string | null }): JSX.Element {
  const { health, error } = useOperationsHealth();
  if (!health) return error ? <StateView state="error" title="读不到数据集状态" detail={error} /> : <StateView state="loading" detail="正在读取每个数据集的日期。" />;
  const datasets = worstFirst(health.datasets);
  const subject = datasets.find(({ id }) => id === requested) ?? datasets[0];
  return (
    <div className="atlas-split">
      <DatasetFreshness datasets={datasets} selected={subject.id} />
      <DatasetDetail key={subject.id} dataset={subject} />
    </div>
  );
}
