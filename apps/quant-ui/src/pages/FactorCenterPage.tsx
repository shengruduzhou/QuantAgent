import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import type { Factor, FactorDiscovery, FactorLibrary, FactorState, JobSummary } from "../api/types";
import { StateView } from "../components/StateView";
import { isActive } from "../domain/jobs";
import { useApi } from "../hooks/useApi";
import { chinaTime, formatNumber } from "../utils/format";
import { DiscoveryLauncher } from "../vnext/factors/DiscoveryLauncher";
import { DiscoveryResult } from "../vnext/factors/DiscoveryResult";
import { FactorDetail } from "../vnext/factors/FactorDetail";
import { LastJob } from "../vnext/operations/JobReport";
import { ResultTable, useSubject, type ResultColumn } from "../vnext/research/ResultTable";
import { WithdrawnToggle, countByStanding } from "../vnext/research/standing";
import { SegmentedTabs, TruthNotice, WorkbenchHeader } from "../vnext/workbench/InstitutionalWorkbench";
import { Field } from "../vnext/workbench/fields";

const STATES: Record<FactorState, string> = { measured: "有读数", not_computable: "算不出", unmeasured: "没有评估" };

const RUN_COLUMNS: ResultColumn<FactorDiscovery>[] = [
  { header: "时间", cell: ({ finishedAt }) => chinaTime(finishedAt) ?? "未知" },
  { header: "预测周期", cell: ({ horizonDays }) => (horizonDays ? `${horizonDays} 个交易日` : "没有记录") },
  { header: "公式", numeric: true, fact: true, cell: ({ candidates }) => candidates.length },
  { header: "入选", numeric: true, cell: ({ candidates }) => candidates.filter(({ accepted }) => accepted).length },
];

const found = (factor: Factor, text: string): boolean =>
  [factor.name, factor.alias, factor.family, factor.description].some((value) => value?.toLowerCase().includes(text));

function FactorTable({ factors, selected, horizon, onSelect }: {
  factors: Factor[];
  selected: string | undefined;
  horizon: string;
  onSelect: (name: string) => void;
}): JSX.Element {
  return (
    <div className="atlas-scroll-x factor-table">
      <table className="atlas-grid" aria-label="因子">
        <thead><tr><th scope="col">因子</th><th scope="col">说明</th><th scope="col" className="num">rank IC{horizon}</th><th scope="col" className="num">ICIR</th><th scope="col" className="num">交易日</th></tr></thead>
        <tbody>{factors.map((factor) => (
          <tr key={factor.name} aria-selected={factor.name === selected} onClick={() => onSelect(factor.name)}>
            <th scope="row"><button type="button" aria-pressed={factor.name === selected} onClick={() => onSelect(factor.name)}>{factor.name}</button></th>
            <td>{factor.description ?? factor.family}</td>
            {factor.state === "measured"
              ? <><td className="num">{formatNumber(factor.rankIc, 4)}</td><td className="num">{formatNumber(factor.icir)}</td><td className="num">{formatNumber(factor.dates, 0)}</td></>
              : <td className="num" colSpan={3}>{STATES[factor.state]}</td>}
          </tr>
        ))}</tbody>
      </table>
    </div>
  );
}

function Library({ library }: { library: FactorLibrary }): JSX.Element {
  const [search, setSearch] = useSearchParams();
  const [state, setState] = useState<FactorState | null>(null);
  const [text, setText] = useState("");
  const { factors, evaluations, unused, caveats } = library;
  const requested = search.get("factor");
  const linked = factors.find(({ name, alias }) => requested !== null && (name === requested || alias === requested));
  const shown = state ?? linked?.state ?? (evaluations.length ? "measured" : "unmeasured");
  const needle = text.trim().toLowerCase();
  const listed = factors.filter((factor) => (needle ? found(factor, needle) : factor.state === shown));
  const subject = linked ?? listed[0];
  const horizons = new Set(evaluations.map(({ horizonDays }) => horizonDays));
  const select = (name: string): void => setSearch((current) => {
    const next = new URLSearchParams(current);
    next.set("factor", name);
    return next;
  }, { replace: true });

  return (
    <>
      {requested && !linked ? <TruthNotice tone="warning">没有叫 {requested} 的因子。</TruthNotice> : null}
      {evaluations.length ? null : <StateView state="empty" title="没有可以引用的因子评估" detail="下面只有公式，没有读数。要先由研究部门在认证面板上评估，再回到这里看。" />}
      <div className="atlas-split">
        <section className="atlas-surface" aria-label="因子列表">
          <header className="atlas-surface-header"><h2>{needle ? `找到 ${listed.length} 个` : `${STATES[shown]} ${listed.length} 个`}</h2><small>按 rank IC 的大小排列，不分正负</small></header>
          <div className="atlas-surface-body">
            <Field label="查找因子">{(control) => <input {...control} type="search" value={text} placeholder="名字、来源或说明" onChange={(event) => setText(event.target.value)} />}</Field>
            {needle ? null : <SegmentedTabs label="评估状态" active={shown} onChange={setState} items={(Object.keys(STATES) as FactorState[]).map((id) => ({ id, label: STATES[id], count: factors.filter((factor) => factor.state === id).length }))} />}
          </div>
          {listed.length
            ? <FactorTable factors={listed} selected={subject?.name} horizon={horizons.size === 1 && evaluations[0].horizonDays ? `（${evaluations[0].horizonDays} 日）` : ""} onSelect={select} />
            : <div className="atlas-surface-body"><p className="atlas-note">没有匹配的因子。</p></div>}
        </section>
        {subject ? <FactorDetail factor={subject} evaluation={evaluations.find(({ id }) => id === subject.evaluation)} /> : null}
      </div>
      {caveats.length || unused.length ? (
        <section className="atlas-surface" aria-label="读数时注意">
          <header className="atlas-surface-header"><h2>读数时注意</h2></header>
          <div className="atlas-surface-body">
            {caveats.length ? <ul className="reason-list">{caveats.map((caveat) => <li key={caveat}>{caveat}</li>)}</ul> : null}
            {unused.length ? <details><summary>没有采用的评估 {unused.length} 份</summary><ul className="issue-list">{unused.map(({ path, reason }) => <li key={path}><strong>{reason}</strong><p><code>{path}</code></p></li>)}</ul></details> : null}
          </div>
        </section>
      ) : null}
    </>
  );
}

export function FactorCenterPage(): JSX.Element {
  const library = useApi<FactorLibrary>(["factors"], "/factors");
  const jobs = useApi<JobSummary[]>(["global-activity-jobs"], "/jobs", undefined, { refetchInterval: 5_000, staleTime: 2_000 });
  const job = jobs.data?.data.find((item) => item.type === "factor-discovery");
  // The status is part of the key: a run that just finished is read once more.
  const discoveries = useApi<FactorDiscovery[]>(["factor-discoveries", job?.id, job?.status], jobs.isPending ? null : "/factors/discoveries");
  const { subject, listed, missing, select, showWithdrawn, setShowWithdrawn } = useSubject(discoveries.data?.data, ["run"]);
  const inputs = library.data?.data.discovery;
  const launcher = inputs ? <DiscoveryLauncher inputs={inputs} running={Boolean(job && isActive(job))} /> : <StateView state="empty" title="现在不能寻找新因子" detail="缺少认证面板的 adjusted_market_panel.parquet 或 labels.parquet。" />;

  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader
        eyebrow="研究"
        title="因子实验室"
        description="每个因子单独的预测力。都是没扣成本的统计读数，不代表能赚钱。"
        actions={<WithdrawnToggle count={countByStanding(discoveries.data?.data ?? []).withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />}
      />
      <LastJob key={job?.id} job={job} />
      {library.error ? <StateView state="error" title="读不到因子" detail={library.error.message} />
        : library.data ? <Library library={library.data.data} />
          : <StateView state="loading" detail="正在读取因子和它们的评估。" />}
      {missing ? <TruthNotice tone="warning">链接指定的因子发现 {missing} 不存在。</TruthNotice> : null}
      {discoveries.error ? <StateView state="error" title="读不到因子发现的记录" detail={discoveries.error.message} /> : null}
      {subject ? (
        <>
          <section className="atlas-surface" aria-label="因子发现记录">
            <header className="atlas-surface-header"><h2>因子发现</h2></header>
            <ResultTable label="因子发现记录" results={listed} columns={RUN_COLUMNS} name={({ path }) => path.split("/").at(-1)} subjectId={subject.id} onSelect={select} />
          </section>
          <DiscoveryResult key={subject.id} run={subject} />
        </>
      ) : null}
      {library.data && discoveries.data ? <details className="atlas-disclosure"><summary>寻找新因子</summary>{launcher}</details> : null}
    </div>
  );
}
