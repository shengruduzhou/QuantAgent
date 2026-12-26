import { Link } from "react-router-dom";
import { StateView } from "../../components/StateView";
import { useOperationsHealth } from "../../hooks/useOperationsHealth";
import type { DatasetHealth, HealthFinding } from "../../api/operations";
import { DatasetFreshness, DatasetState, openFindings, worstFirst } from "../dashboard/DataTimeliness";
import { Findings, countsStocks } from "../operations/Finding";
import { Command, Fact, Path } from "../workbench/parts";
import { Coverage } from "./Coverage";
import { MissingStocks } from "./MissingStocks";
import { t } from "../../i18n";

function DatasetDetail({ dataset, findings }: { dataset: DatasetHealth; findings: HealthFinding[] }): JSX.Element {
  const { sourcePath: path, status, detail } = dataset;
  return (
    <aside id="dataset" className="atlas-surface" aria-label={t("选中的数据集")}>
      <header className="atlas-surface-header"><h2>{dataset.label}</h2><div className="atlas-row"><DatasetState status={status} findings={findings} /></div></header>
      <div className="atlas-surface-body">
        {findings.length ? (
          <>
            <h3>{t("健康检查里没有通过的")}</h3>
            <div className="ops-findings"><Findings findings={findings} /></div>
            <Link className="ops-link" to="/">{t("在今日总览看全部检查")}</Link>
          </>
        ) : null}
        {findings.some(countsStocks) ? <MissingStocks /> : null}
        <dl className="atlas-facts">
          <Fact label={t("用于")}>{dataset.feeds}</Fact>
          <Fact label={dataset.cadence === "reference" ? t("刷新于") : t("覆盖到")}>{dataset.coveredThrough ?? t("未知")}{detail ? <small>{detail}</small> : null}</Fact>
          <Fact label={t("更新")}>{dataset.updatedBy}{dataset.command ? <Command>{dataset.command}</Command> : null}</Fact>
          <Fact label={t("文件")}>{path ? <Path>{path}</Path> : t("没有找到")}</Fact>
        </dl>
        {path?.endsWith(".parquet") ? <Coverage key={path} path={path} dateColumn="trade_date" symbolColumn="symbol" scoredFrom={dataset.scoredFrom} /> : null}
      </div>
    </aside>
  );
}

/** Every dataset the pipeline and research depend on: how current it is and who refreshes it. */
export function DatasetsView({ requested }: { requested: string | null }): JSX.Element {
  const { health, error } = useOperationsHealth();
  if (!health) return error ? <StateView state="error" title={t("读不到数据集状态")} detail={error} /> : <StateView state="loading" detail={t("正在读取每个数据集的日期。")} />;
  const datasets = worstFirst(health.datasets);
  const { findings } = health.pipeline.healthcheck;
  const subject = datasets.find(({ id }) => id === requested) ?? datasets[0];
  return (
    <div className="atlas-split">
      <DatasetFreshness datasets={datasets} findings={findings} selected={subject.id} opens="dataset" />
      <DatasetDetail key={subject.id} dataset={subject} findings={openFindings(subject, findings)} />
    </div>
  );
}
