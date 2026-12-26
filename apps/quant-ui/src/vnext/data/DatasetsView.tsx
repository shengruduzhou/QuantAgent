import { StateView } from "../../components/StateView";
import { useOperationsHealth } from "../../hooks/useOperationsHealth";
import type { DatasetHealth } from "../../api/operations";
import { DatasetFreshness, worstFirst } from "../dashboard/DataTimeliness";
import { DATASET } from "../operations/labels";
import { Command, Fact, Path } from "../workbench/parts";
import { Coverage } from "./Coverage";
import { t } from "../../i18n";

function DatasetDetail({ dataset }: { dataset: DatasetHealth }): JSX.Element {
  const { sourcePath: path, status, detail } = dataset;
  const state = DATASET[status];
  return (
    <aside id="dataset" className="atlas-surface" aria-label={t("选中的数据集")}>
      <header className="atlas-surface-header"><h2>{dataset.label}</h2><span className="ops-state" data-tone={state.tone}>{state.label}</span></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts">
          <Fact label={t("用于")}>{dataset.feeds}</Fact>
          <Fact label={dataset.cadence === "reference" ? t("刷新于") : t("覆盖到")}>{dataset.coveredThrough ?? t("未知")}{detail ? <small>{detail}</small> : null}</Fact>
          <Fact label={t("更新")}>{dataset.updatedBy}{dataset.command ? <Command>{dataset.command}</Command> : null}</Fact>
          <Fact label={t("文件")}>{path ? <Path>{path}</Path> : t("没有找到")}</Fact>
        </dl>
        {path?.endsWith(".parquet") ? <Coverage key={path} path={path} dateColumn="trade_date" symbolColumn="symbol" /> : null}
      </div>
    </aside>
  );
}

/** Every dataset the pipeline and research depend on: how current it is and who refreshes it. */
export function DatasetsView({ requested }: { requested: string | null }): JSX.Element {
  const { health, error } = useOperationsHealth();
  if (!health) return error ? <StateView state="error" title={t("读不到数据集状态")} detail={error} /> : <StateView state="loading" detail={t("正在读取每个数据集的日期。")} />;
  const datasets = worstFirst(health.datasets);
  const subject = datasets.find(({ id }) => id === requested) ?? datasets[0];
  return (
    <div className="atlas-split">
      <DatasetFreshness datasets={datasets} selected={subject.id} opens="dataset" />
      <DatasetDetail key={subject.id} dataset={subject} />
    </div>
  );
}
