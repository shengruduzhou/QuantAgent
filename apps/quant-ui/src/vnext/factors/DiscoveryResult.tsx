import type { FactorDiscovery } from "../../api/types";
import { formatNumber } from "../../utils/format";
import { WithdrawnNotice } from "../research/standing";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { ScrollTable } from "../workbench/parts";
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
        <ScrollTable label={t("候选因子")}>
          <thead><tr><th scope="col">{t("公式和结果")}</th><th scope="col" className="num">{t("训练段 rank IC")}</th><th scope="col" className="num">{t("验证段 rank IC")}</th></tr></thead>
          <tbody>{run.candidates.map((candidate) => (
            <tr key={candidate.name}>
              <th scope="row"><code>{candidate.formula ?? candidate.name}</code><small>{t("{0}：{1}", candidate.accepted ? t("入选") : t("淘汰"), candidate.reason)}</small></th>
              <td className="num">{ic(candidate.trainRankIc)}</td>
              <td className="num">{ic(candidate.validationRankIc)}</td>
            </tr>
          ))}</tbody>
        </ScrollTable>
      </section>
    </>
  );
}
