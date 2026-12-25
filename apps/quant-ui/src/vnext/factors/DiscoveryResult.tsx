import type { FactorDiscovery } from "../../api/types";
import { formatNumber } from "../../utils/format";
import { WithdrawnNotice } from "../research/standing";
import { DataTable } from "../workbench/DataTable";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { t } from "../../i18n";

const ic = (value: number | null): string => (value === null ? t("没有算出") : formatNumber(value, 4));

/** What one discovery run tried, and why each formula was kept or dropped. */
export function DiscoveryResult({ run }: { run: FactorDiscovery }): JSX.Element {
  const accepted = run.candidates.filter((candidate) => candidate.accepted).length;
  return (
    <>
      <WithdrawnNotice result={run} />
      {run.modelRounds === 0 ? <TruthNotice tone="warning">{t("这次要求用语言模型，但它一轮也没有回答。候选全部来自固定模板。")}</TruthNotice> : null}
      <section className="atlas-surface" aria-label={t("候选因子")} data-withdrawn={run.standing === "withdrawn"}>
        <header className="atlas-surface-header">
          <h2>{t("试了 {0} 个公式，入选 {1} 个", run.candidates.length, accepted)}</h2>
          <small>{run.cumulativeTrials === null ? t("累计试验没有记录") : t("同类研究累计 {0} 次", run.cumulativeTrials)}</small>
        </header>
        {accepted ? <p className="atlas-note atlas-surface-body">{t("{0}。", run.standingReasons.join(t("；")))}</p> : null}
        <DataTable
          label={t("候选因子")} rows={run.candidates} rowKey={({ name }) => name}
          note={({ accepted, reason }) => t("{0}：{1}", accepted ? t("入选") : t("淘汰"), reason)}
          columns={[
            { header: t("公式和结果"), cell: ({ formula, name }) => <code>{formula ?? name}</code> },
            { header: t("训练段 rank IC"), numeric: true, cell: ({ trainRankIc }) => ic(trainRankIc) },
            { header: t("验证段 rank IC"), numeric: true, cell: ({ validationRankIc }) => ic(validationRankIc) },
          ]}
        />
      </section>
    </>
  );
}
