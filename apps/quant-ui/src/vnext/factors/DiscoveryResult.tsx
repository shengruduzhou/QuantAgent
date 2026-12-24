import type { FactorDiscovery } from "../../api/types";
import { formatNumber } from "../../utils/format";
import { WithdrawnNotice } from "../research/standing";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { ScrollTable } from "../workbench/parts";

const ic = (value: number | null): string => (value === null ? "没有算出" : formatNumber(value, 4));

/** What one discovery run tried, and why each formula was kept or dropped. */
export function DiscoveryResult({ run }: { run: FactorDiscovery }): JSX.Element {
  const accepted = run.candidates.filter((candidate) => candidate.accepted).length;
  return (
    <>
      <WithdrawnNotice result={run} />
      {run.modelRounds === 0 ? <TruthNotice tone="warning">这次要求用语言模型，但它一轮也没有回答。候选全部来自固定模板。</TruthNotice> : null}
      <section className="atlas-surface" aria-label="候选因子" data-withdrawn={run.standing === "withdrawn"}>
        <header className="atlas-surface-header">
          <h2>试了 {run.candidates.length} 个公式，入选 {accepted} 个</h2>
          <small>{run.cumulativeTrials === null ? "累计试验没有记录" : `同类研究累计 ${run.cumulativeTrials} 次`}</small>
        </header>
        {accepted ? <p className="atlas-note atlas-surface-body">{run.standingReasons.join("；")}。</p> : null}
        <ScrollTable label="候选因子">
          <thead><tr><th scope="col">公式和结果</th><th scope="col" className="num">训练段 rank IC</th><th scope="col" className="num">验证段 rank IC</th></tr></thead>
          <tbody>{run.candidates.map((candidate) => (
            <tr key={candidate.name}>
              <th scope="row"><code>{candidate.formula ?? candidate.name}</code><small>{candidate.accepted ? "入选" : "淘汰"}：{candidate.reason}</small></th>
              <td className="num">{ic(candidate.trainRankIc)}</td>
              <td className="num">{ic(candidate.validationRankIc)}</td>
            </tr>
          ))}</tbody>
        </ScrollTable>
      </section>
    </>
  );
}
