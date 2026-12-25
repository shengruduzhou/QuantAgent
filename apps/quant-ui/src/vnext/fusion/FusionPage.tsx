import { isActive } from "../../domain/jobs";
import type { FusionOptions, FusionSearch, FusionSearchDetail, JobSummary } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatPercent } from "../../utils/format";
import { LastJob } from "../operations/JobReport";
import { ResultTable, useSubject } from "../research/ResultTable";
import { WithdrawnNotice, WithdrawnToggle, countByStanding } from "../research/standing";
import type { Column } from "../workbench/DataTable";
import { TruthNotice, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { SearchLauncher } from "./SearchLauncher";
import { SearchResult } from "./SearchResult";
import { t } from "../../i18n";

const COLUMNS: Array<Column<FusionSearch>> = [
  { header: t("北京时间"), short: true, cell: ({ generatedAt }) => chinaTime(generatedAt) ?? t("未知") },
  { header: t("持有周期"), minor: true, cell: ({ horizonDays }) => (horizonDays ? t("{0} 个交易日", horizonDays) : t("没有记录")) },
  { header: t("首选方案"), cell: ({ preferred }) => preferred?.label ?? t("没有") },
  { header: t("年化超额"), numeric: true, cell: ({ preferred }) => formatPercent(preferred?.excessReturn) },
  { header: t("结果"), cell: ({ headline }) => headline },
];

function Detail({ search }: { search: FusionSearch }): JSX.Element {
  const query = useApi<FusionSearchDetail>(["fusion-run", search.id], `/fusion/runs/${encodeURIComponent(search.id)}`);
  if (query.error) return <StateView state="error" title={t("读不到这次搜索")} detail={query.error.message} />;
  return query.data ? <SearchResult search={query.data.data} /> : <StateView state="loading" detail={t("正在读取这次搜索的结果。")} />;
}

export function FusionPage(): JSX.Element {
  const jobs = useApi<JobSummary[]>(["global-activity-jobs"], "/jobs", undefined, { refetchInterval: 5_000, staleTime: 2_000 });
  const job = jobs.data?.data.find((item) => item.type === "fusion-search");
  // The status is part of the key: a search that just finished is read once more.
  const searches = useApi<FusionSearch[]>(["fusion-runs", job?.id, job?.status], jobs.isPending ? null : "/fusion/runs");
  const options = useApi<FusionOptions | null>(["fusion-options"], "/fusion/options", undefined, { staleTime: 60_000 });
  const { subject, listed, missing, select, showWithdrawn, setShowWithdrawn } = useSubject(searches.data?.data, ["run"]);
  const running = Boolean(job && isActive(job));
  const withdrawn = countByStanding(searches.data?.data ?? []).withdrawn;
  const offered = options.data?.data;

  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader
        title={t("因子融合")}
        description={t("把几个因子按不同权重合成一个分数，在滚动样本外比较，看融合有没有赢过单个因子。")}
        actions={<WithdrawnToggle count={withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />}
      />
      {missing ? <TruthNotice tone="warning">{t("链接指定的搜索 {0} 不存在。{1}", missing, subject ? t("下面是 {0}。", subject.id) : "")}</TruthNotice> : null}
      <LastJob key={job?.id} job={job} />
      {searches.error ? <StateView state="error" title={t("读不到搜索记录")} detail={searches.error.message} />
        : !searches.data ? <StateView state="loading" detail={t("正在读取搜索记录。")} />
          : subject ? (
            <>
              <section className="atlas-surface" aria-label={t("搜索记录")}>
                <ResultTable label={t("搜索记录")} results={listed} columns={COLUMNS} name={(search) => search.id} subjectId={subject.id} onSelect={select} />
              </section>
              <WithdrawnNotice result={subject} />
              <Detail key={subject.id} search={subject} />
            </>
          ) : <TruthNotice>{t("{0}在下面选因子，启动一次。", withdrawn ? t("现有 {0} 次搜索全部作废。", withdrawn) : t("还没有做过融合搜索。"))}</TruthNotice>}
      {options.error ? <StateView state="error" title={t("读不到认证数据")} detail={options.error.message} />
        : !options.data || searches.isPending ? null
          : !offered ? <StateView state="empty" title={t("现在不能启动搜索")} detail={options.data.issues[0]?.message ?? t("没有认证的训练面板。")} />
            : !subject ? <SearchLauncher options={offered} running={running} />
              : <details className="atlas-disclosure"><summary>{t("启动一次新的搜索")}</summary><SearchLauncher options={offered} running={running} /></details>}
    </div>
  );
}
