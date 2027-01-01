import { Fragment, useState } from "react";
import { useSearchParams } from "react-router-dom";
import type { Factor, FactorDiscovery, FactorFault, FactorLibrary, FactorState } from "../api/types";
import { StateView } from "../components/StateView";
import { isActive } from "../domain/jobs";
import { useApi } from "../hooks/useApi";
import { useJobs } from "../hooks/useJobs";
import { chinaTime, formatNumber } from "../utils/format";
import { DiscoveryLauncher } from "../vnext/factors/DiscoveryLauncher";
import { DiscoveryResult } from "../vnext/factors/DiscoveryResult";
import { FactorDetail } from "../vnext/factors/FactorDetail";
import { EveningListView } from "../vnext/factors/EveningList";
import { ModelInputsView } from "../vnext/factors/ModelInputs";
import { LastJob } from "../vnext/operations/JobReport";
import { Chosen, ResultTable, useSubject } from "../vnext/research/ResultTable";
import { WithdrawnToggle, countByStanding } from "../vnext/research/standing";
import { DataTable, type Column } from "../vnext/workbench/DataTable";
import { SegmentedTabs, TruthNotice, WorkbenchHeader } from "../vnext/workbench/InstitutionalWorkbench";
import { Term } from "../vnext/workbench/Term";
import { Field } from "../vnext/workbench/fields";
import { Path } from "../vnext/workbench/parts";
import { t } from "../i18n";

/** A reading made with a wrong input stands in a group of its own: it cannot be ranked with the others, however strong it looks. */
type Shown = FactorState | FactorFault;
const STATES: Record<Shown, string> = { measured: t("读数可用"), volume: t("读数存疑"), average_price: t("读数作废"), not_computable: t("无法计算"), unmeasured: t("没有评估") };
const MARK: Record<FactorFault, string> = { volume: "‡", average_price: "†" };
const shownIn = ({ state, fault }: Factor): Shown => fault ?? state;

const RUN_COLUMNS: Array<Column<FactorDiscovery>> = [
  { header: t("北京时间"), short: true, cell: ({ finishedAt }) => chinaTime(finishedAt) ?? t("未知") },
  { header: t("预测周期"), cell: ({ horizonDays }) => (horizonDays ? t("{0} 个交易日", horizonDays) : t("没有记录")) },
  { header: t("公式"), numeric: true, fact: true, cell: ({ candidates }) => candidates.length },
  { header: t("入选"), numeric: true, cell: ({ candidates }) => candidates.filter(({ accepted }) => accepted).length },
];

const found = (factor: Factor, text: string): boolean =>
  [factor.name, factor.alias, factor.family, factor.description, factor.formula].some((value) => value?.toLowerCase().includes(text));

function FactorTable({ factors, selected, horizon, onSelect }: {
  factors: Factor[];
  selected: string | undefined;
  horizon: string;
  onSelect: (name: string) => void;
}): JSX.Element {
  return (
    <DataTable
      label={t("因子")} rows={factors} rowKey={({ name }) => name} selected={selected} onSelect={onSelect} opens="factor" height="page" withdrawn={({ fault }) => fault === "average_price"}
      columns={[
        { header: t("因子"), short: true, cell: ({ name }) => name },
        { header: t("说明"), minor: true, cell: ({ description, family }) => description ?? family },
        { header: <><Term id="rank-ic">rank IC</Term>{horizon}</>, numeric: true, cell: ({ state, rankIc, fault }) => (state === "measured" ? [formatNumber(rankIc, 4), fault && MARK[fault]].filter(Boolean).join(" ") : STATES[state]) },
        { header: <Term id="icir">ICIR</Term>, numeric: true, cell: ({ state, icir }) => (state === "measured" ? formatNumber(icir) : "") },
        { header: t("交易日"), numeric: true, fact: true, cell: ({ state, dates }) => (state === "measured" ? formatNumber(dates, 0) : "") },
      ]}
    />
  );
}

/** Said once for the whole list: how many readings count, and what the two marks mean. */
function WrongInputs({ count }: { count: (group: Shown) => number }): JSX.Element | null {
  const [usable, doubtful, invalid] = [count("measured"), count("volume"), count("average_price")];
  if (!doubtful && !invalid) return null;
  const lines = [
    t("{0} 个读数里 {1} 个可用。其余的输入有错，要重新评估，不能用来挑选因子。", usable + doubtful + invalid, usable),
    doubtful ? t("‡ 存疑 {0} 个：成交量在送转除权日会跳变，没有调整；影响多大没有量过。", doubtful) : "",
    invalid ? t("† 作废 {0} 个：成交均价没有复权，其他价格都复权了，所以读数不代表因子的定义。", invalid) : "",
  ].filter(Boolean);
  return <TruthNotice tone="warning">{lines.map((line, at) => <Fragment key={line}>{at ? <br /> : null}{line}</Fragment>)}</TruthNotice>;
}

function Library({ library }: { library: FactorLibrary }): JSX.Element {
  const [search, setSearch] = useSearchParams();
  const [state, setState] = useState<Shown | null>(null);
  const [text, setText] = useState("");
  const { factors, evaluations, unused, caveats } = library;
  const requested = search.get("factor");
  const linked = factors.find(({ name, alias }) => requested !== null && (name === requested || alias === requested));
  const groups = Object.keys(STATES) as Shown[];
  const count = (group: Shown): number => factors.filter((factor) => shownIn(factor) === group).length;
  const shown = state ?? (linked && shownIn(linked)) ?? (evaluations.length ? groups.find(count) : undefined) ?? "unmeasured";
  const needle = text.trim().toLowerCase();
  const listed = factors.filter((factor) => (needle ? found(factor, needle) : shownIn(factor) === shown));
  const subject = linked ?? listed[0];
  const horizons = new Set(evaluations.map(({ horizonDays }) => horizonDays));
  const select = (name: string): void => setSearch((current) => {
    const next = new URLSearchParams(current);
    next.set("factor", name);
    return next;
  }, { replace: true });

  return (
    <>
      {requested && !linked ? <TruthNotice tone="warning">{t("没有叫 {0} 的因子。", requested)}</TruthNotice> : null}
      {evaluations.length ? null : <StateView state="empty" title={t("没有可以引用的因子评估")} detail={t("下面只有公式，没有读数。要先由研究部门在认证面板上评估，再回到这里看。")} />}
      <div className="atlas-split">
        <section className="atlas-surface" aria-label={t("因子列表")}>
          <header className="atlas-surface-header"><h2>{needle ? t("找到 {0} 个", listed.length) : t("{0} {1} 个", STATES[shown], listed.length)}</h2><small>{t("按 rank IC 的大小排列，不分正负")}{needle && listed.some(({ fault }) => fault) ? t("；‡ 和 † 的排在可用的后面") : null}</small></header>
          <div className="atlas-surface-body">
            <Field label={t("查找因子")}>{(control) => <input {...control} type="search" value={text} placeholder={t("名字、来源、说明或公式")} onChange={(event) => setText(event.target.value)} />}</Field>
            {needle ? null : <SegmentedTabs label={t("评估状态")} active={shown} onChange={setState} items={groups.map((id) => ({ id, label: STATES[id], count: count(id) })).filter((group) => group.count || !(group.id in MARK))} />}
            <WrongInputs count={count} />
          </div>
          {listed.length
            ? <FactorTable factors={listed} selected={subject?.name} horizon={horizons.size === 1 && evaluations[0].horizonDays ? t("（{0} 日）", evaluations[0].horizonDays) : ""} onSelect={select} />
            : <div className="atlas-surface-body"><p className="atlas-note">{t("没有匹配的因子。")}</p></div>}
        </section>
        {subject ? <FactorDetail factor={subject} evaluation={evaluations.find(({ id }) => id === subject.evaluation)} /> : null}
      </div>
      {caveats.length || unused.length ? (
        <section className="atlas-surface" aria-label={t("读数时注意")}>
          <header className="atlas-surface-header"><h2>{t("读数时注意")}</h2></header>
          <div className="atlas-surface-body">
            {caveats.length ? <ul className="reason-list">{caveats.map((caveat) => <li key={caveat}>{caveat}</li>)}</ul> : null}
            {unused.length ? <details><summary>{t("没有采用的评估 {0} 份", unused.length)}</summary><ul className="issue-list">{unused.map(({ path, reason }) => <li key={path}><strong>{reason}</strong><p><Path>{path}</Path></p></li>)}</ul></details> : null}
          </div>
        </section>
      ) : null}
    </>
  );
}

const VIEWS = [{ id: "factors", label: t("单因子读数") }, { id: "model", label: t("混合模型") }, { id: "list", label: t("晚间名单") }] as const;

/** Three views of one page: each factor on its own, what goes into the model that joins them, and its list of an evening. */
export function FactorCenterPage(): JSX.Element {
  const [search, setSearch] = useSearchParams();
  const view = VIEWS.find(({ id }) => id === search.get("view"))?.id ?? "factors";
  const tabs = <SegmentedTabs label={t("因子视图")} items={[...VIEWS]} active={view} onChange={(next) => setSearch(next === "factors" ? {} : { view: next })} />;
  if (view === "model") {
    return (
      <div className="page institutional-workbench">
        <WorkbenchHeader title={t("因子实验室")} description={t("混合模型读哪些指标、各自怎么定义、数据表到了哪一步。")} />
        {tabs}
        <ModelInputsView />
      </div>
    );
  }
  if (view === "list") {
    return (
      <div className="page institutional-workbench">
        <WorkbenchHeader title={t("因子实验室")} description={t("混合模型每隔五个交易日在晚上给出的名单。只看，不下单。")} />
        {tabs}
        <EveningListView />
      </div>
    );
  }
  return <FactorReadings tabs={tabs} />;
}

function FactorReadings({ tabs }: { tabs: JSX.Element }): JSX.Element {
  const library = useApi<FactorLibrary>(["factors"], "/factors");
  const jobs = useJobs();
  const job = jobs.data?.data.find((item) => item.type === "factor-discovery");
  // The status is part of the key: a run that just finished is read once more.
  const discoveries = useApi<FactorDiscovery[]>(["factor-discoveries", job?.id, job?.status], jobs.isPending ? null : "/factors/discoveries");
  const { subject, listed, missing, select, showWithdrawn, setShowWithdrawn } = useSubject(discoveries.data?.data, ["run"]);
  const inputs = library.data?.data.discovery;
  const launcher = inputs ? <DiscoveryLauncher inputs={inputs} running={Boolean(job && isActive(job))} /> : <StateView state="empty" title={t("现在不能寻找新因子")} detail={t("缺少认证面板的 adjusted_market_panel.parquet 或 labels.parquet。")} />;

  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader
        title={t("因子实验室")}
        description={t("每个因子单独的预测力。都是没扣成本的统计读数，不代表能赚钱。")}
        actions={<WithdrawnToggle count={countByStanding(discoveries.data?.data ?? []).withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />}
      />
      {tabs}
      <LastJob key={job?.id} job={job} />
      {library.error ? <StateView state="error" title={t("读不到因子")} detail={library.error.message} />
        : library.data ? <Library library={library.data.data} />
          : <StateView state="loading" detail={t("正在读取因子和它们的评估。")} />}
      {missing ? <TruthNotice tone="warning">{t("链接指定的因子发现 {0} 不存在。", missing)}</TruthNotice> : null}
      {discoveries.error ? <StateView state="error" title={t("读不到因子发现的记录")} detail={discoveries.error.message} /> : null}
      {subject ? (
        <>
          <section className="atlas-surface" aria-label={t("因子发现记录")}>
            <header className="atlas-surface-header"><h2>{t("因子发现")}</h2></header>
            <ResultTable label={t("因子发现记录")} results={listed} columns={RUN_COLUMNS} name={({ path }) => path.split("/").at(-1)} subjectId={subject.id} onSelect={select} />
          </section>
          <Chosen><DiscoveryResult key={subject.id} run={subject} /></Chosen>
        </>
      ) : null}
      {library.data && discoveries.data ? <details className="atlas-disclosure"><summary>{t("寻找新因子")}</summary>{launcher}</details> : null}
    </div>
  );
}
