import { useMemo, useState, type ReactNode } from "react";
import { ArrowRight, ListMagnifyingGlass } from "@phosphor-icons/react";
import { Link, useNavigate } from "react-router-dom";
import type { JobSummary, JudgedRun, RunResult, StrategyRunDetail } from "../../api/types";
import { EquityChart } from "../../components/EquityChart";
import { StateView } from "../../components/StateView";
import { isActive } from "../../domain/jobs";
import { useApi } from "../../hooks/useApi";
import { useJobStream } from "../../hooks/useJobStream";
import { beijingTime, chinaTime, formatBytes, formatDuration, formatNumber, formatPercent } from "../../utils/format";
import { JobControls } from "../operations/JobControls";
import { JobChip, JobFailure, JobProgress } from "../operations/JobReport";
import { CheckTable } from "../research/CheckTable";
import { Chosen, ResultTable, useSubject } from "../research/ResultTable";
import { WithdrawnNotice, WithdrawnToggle, countByStanding } from "../research/standing";
import { DataTable, type Column } from "../workbench/DataTable";
import { ActionableState, TruthNotice, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { Fact, Path } from "../workbench/parts";
import { Term } from "../workbench/Term";
import { ResearchQuestions } from "./ResearchQuestions";
import { COMPARISON_LIMIT, RunComparisonTable } from "./RunComparisonTable";
import { t, tx } from "../../i18n";

type Run = JudgedRun & { id: string };

const count = (value: number | null): string => (value === null ? t("未记录") : formatNumber(value, 0));

function Figure({ children }: { children: ReactNode }): JSX.Element {
  return <span className="atlas-figure">{children}</span>;
}

function Measurements({ result, withdrawn }: { result: RunResult; withdrawn: boolean }): JSX.Element | null {
  const { training, governance, backtest } = result;
  if (!training && !governance && !backtest) return null;
  return (
    <section className="atlas-surface" aria-label={t("实测结果")} data-withdrawn={withdrawn}>
      <header className="atlas-surface-header"><h2>{t("实测结果{0}", withdrawn ? t("（作废）") : "")}</h2>{training?.dataRange.start ? <small>{t("{0} 至 {1}", training.dataRange.start, training.dataRange.end)}</small> : null}</header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts" data-columns="2">
          {backtest ? <Fact label={t("扣成本后收益")}><Figure>{formatPercent(backtest.totalReturn)}</Figure><small>{t("最终留出段，{0} 个交易日", backtest.navPoints)}</small></Fact> : null}
          {backtest ? <Fact label={t("最大回撤")}><Figure>{formatPercent(backtest.maxDrawdown)}</Figure></Fact> : null}
          {backtest ? <Fact label={t("成交")}>{tx("{0} 笔{1}", <Figure>{count(backtest.orderCount)}</Figure>, <small>{t("另有 {0} 笔被 T+1、涨跌停、停牌、整手或成交量上限拦下", count(backtest.skippedOrderCount))}</small>)}</Fact> : null}
          {training ? <Fact label={t("Rank IC 均值")}><Figure>{formatNumber(training.rankIcMean, 4)}</Figure><small>{t("{0}{1} 折，{2} 个特征", training.horizons.length ? t("{0} 天周期平均，", training.horizons.join(t("、"))) : "", count(training.foldCount), count(training.featureCount))}</small></Fact> : null}
          {training ? <Fact label={t("命中率")}><Figure>{formatPercent(training.hitRate)}</Figure><small>{t("{0} 个评估交易日", count(training.evaluatedDays))}</small></Fact> : null}
          {governance ? <Fact label={<Term id="pbo">{t("过拟合概率（PBO）")}</Term>}><Figure>{formatNumber(governance.pbo, 3)}</Figure><small>{t("累计 {0} 次试验，{1} 个交易日", count(governance.cumulativeTrials), count(governance.observedDays))}</small></Fact> : null}
          {governance ? <Fact label={<Term id="dsr">DSR</Term>}><Figure>{formatNumber(governance.dsrProbability, 3)}</Figure><small>{t("按试验次数校正后的 Sharpe 概率")}</small></Fact> : null}
          {governance ? <Fact label={<Term id="spa">{t("SPA 检验 p 值")}</Term>}><Figure>{formatNumber(governance.spaPValue, 3)}</Figure></Fact> : null}
        </dl>
        {training?.sampleWarning ? <TruthNotice tone="warning">{training.sampleWarning}</TruthNotice> : null}
        {backtest?.nav.length ? <EquityChart points={backtest.nav} withdrawn={withdrawn} /> : null}
      </div>
    </section>
  );
}

function Candidates({ candidates, withdrawn }: { candidates: NonNullable<RunResult["candidates"]>; withdrawn: boolean }): JSX.Element {
  return (
    <section className="atlas-surface" aria-label={t("候选组合")} data-withdrawn={withdrawn}>
      <header className="atlas-surface-header"><h2>{t("候选组合{0}", withdrawn ? t("（作废）") : "")}</h2><small>{t("只用早期数据挑选，每一组都计入试验次数")}</small></header>
      <DataTable
        label={t("候选组合")} rows={candidates} rowKey={({ id }) => id}
        columns={[
          { header: t("组合"), cell: ({ label, selected }) => <span className="atlas-row">{label}{selected ? <span className="atlas-chip" data-tone="primary">{t("入选")}</span> : null}</span> },
          { header: t("扣成本后收益"), numeric: true, cell: ({ netReturnAfterCosts }) => formatPercent(netReturnAfterCosts) },
          { header: t("年化"), numeric: true, cell: ({ annualisedReturn }) => formatPercent(annualisedReturn) },
          { header: t("最大回撤"), numeric: true, cell: ({ maxDrawdown }) => formatPercent(maxDrawdown) },
          { header: "Sharpe", numeric: true, cell: ({ sharpe }) => formatNumber(sharpe) },
          { header: t("成交笔数"), numeric: true, minor: true, cell: ({ tradeCount }) => count(tradeCount) },
        ]}
      />
    </section>
  );
}

function Verdict({ run, job, result }: { run: Run; job: JobSummary | null; result: RunResult | undefined }): JSX.Element {
  const { headline, reasons, remediation } = run.conclusion;
  return (
    <aside className="atlas-stack">
      <section className="atlas-surface" data-rail={run.standing === "withdrawn" ? "danger" : undefined} aria-label={t("结论")}>
        <header className="atlas-surface-header"><h2>{run.standing === "withdrawn" ? t("当时的结论") : t("结论")}</h2><JobChip job={job} /></header>
        <div className="atlas-surface-body">
          <p><strong>{headline}</strong></p>
          {reasons.length ? <ul className="reason-list">{reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul> : null}
          <dl className="atlas-facts">
            {remediation && run.standing !== "withdrawn" ? <Fact label={t("下一步")}>{remediation}</Fact> : null}
            <Fact label={t("策略")}>{run.strategyName}<small>{t("版本 {0}", run.strategyVersion)}</small></Fact>
            <Fact label={t("启动时间")}>{beijingTime(run.createdAt) ?? t("未知")}{run.attempts > 1 ? <small>{t("第 {0} 次尝试", run.attempts)}</small> : null}</Fact>
            <Fact label={t("耗时")}>{formatDuration(job?.elapsedSeconds)}</Fact>
            <Fact label={t("目录")}><Path>{run.outputDir}</Path>{result?.artifacts ? <small>{t("{0} 个文件，{1}", result.artifacts.count, formatBytes(result.artifacts.sizeBytes))}</small> : null}</Fact>
          </dl>
          {job ? <div className="atlas-row"><JobControls job={job} /></div> : null}
          <Link className="ops-link" to={`/council?run=${run.runId}`}>{tx("查看议事会审查 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>
          <Link className="ops-link" to={`/runtime?query=${encodeURIComponent(run.outputDir)}`}>{tx("打开产物文件 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>
        </div>
      </section>
      {result?.stages.some((stage) => !stage.present) ? (
        <section className="atlas-surface" aria-label={t("阶段")}>
          <header className="atlas-surface-header"><h2>{t("阶段")}</h2><small>{t("以写出的文件为准")}</small></header>
          <div className="atlas-surface-body">
            <dl className="atlas-facts">
              {result.stages.map((stage) => (
                <Fact key={stage.id} label={stage.label}>{stage.present ? t("完成，{0}", formatBytes(stage.sizeBytes)) : job?.stages?.some((item) => item.id === stage.id && item.status === "running") ? t("进行中") : t("没有产物")}</Fact>
              ))}
            </dl>
          </div>
        </section>
      ) : null}
    </aside>
  );
}

function Detail({ run }: { run: Run }): JSX.Element {
  const live = Boolean(run.job && isActive(run.job));
  // The status is part of the key: a run that just finished is read once more.
  const detail = useApi<StrategyRunDetail>(["strategy-run", run.runId, run.job?.status], `/strategies/runs/${run.runId}`, undefined, { refetchInterval: live ? 5_000 : false });
  const stream = useJobStream(live ? run.jobId : null);
  const job = detail.data?.data.job ?? run.job ?? null;
  const result = detail.data?.data.result;
  const withdrawn = run.standing === "withdrawn";
  return (
    <div className="atlas-split">
      <Verdict run={run} job={job} result={result} />
      <div className="atlas-stack">
        {job && isActive(job) ? <JobProgress job={job} lines={stream.lines} streamError={stream.error} /> : null}
        {job ? <JobFailure job={job} /> : null}
        {!result ? <StateView state={detail.isPending ? "loading" : "error"} detail={detail.error?.message ?? t("正在读取这次运行的产物。")} /> : (
          <>
            {result.acceptance ? <CheckTable title={t("验收检查")} acceptance={result.acceptance} /> : null}
            <Measurements result={result} withdrawn={withdrawn} />
            {result.candidates?.length ? <Candidates candidates={result.candidates} withdrawn={withdrawn} /> : null}
          </>
        )}
      </div>
    </div>
  );
}

export function ResearchRunsPage(): JSX.Element {
  const navigate = useNavigate();
  const [compared, setCompared] = useState<string[]>([]);
  const query = useApi<JudgedRun[]>(["strategy-runs"], "/strategies/runs", undefined, { refetchInterval: 10_000 });
  const runs = useMemo(() => query.data?.data.map((run) => ({ ...run, id: run.runId })), [query.data]);
  const { subject, listed, missing, select, showWithdrawn, setShowWithdrawn } = useSubject(runs, ["run"]);
  const withdrawn = countByStanding(runs ?? []).withdrawn;
  // Beside the run that is shown in its place: a link leads there, past the questions and the list.
  const gone = missing ? <TruthNotice tone="warning">{t("链接指定的运行 {0} 不存在。{1}", missing, subject ? t("下面是 {0}。", subject.strategyName) : "")}</TruthNotice> : null;

  const columns: Array<Column<Run>> = [
    { header: t("任务状态"), short: true, cell: (run) => <JobChip job={run.job} /> },
    { header: t("启动（北京时间）"), short: true, cell: (run) => chinaTime(run.createdAt) ?? t("未知") },
    { header: t("耗时"), numeric: true, minor: true, fact: true, cell: (run) => formatDuration(run.job?.elapsedSeconds) },
    { header: t("运行结果"), cell: (run) => run.conclusion.headline },
    {
      header: t("对比"),
      cell: (run) => {
        const checked = compared.includes(run.id);
        return (
          <input
            type="checkbox"
            aria-label={t("对比 {0}，{1}", run.strategyName, chinaTime(run.createdAt) ?? run.id)}
            checked={checked}
            disabled={!checked && compared.length >= COMPARISON_LIMIT}
            onClick={(event) => event.stopPropagation()}
            onChange={() => setCompared(checked ? compared.filter((id) => id !== run.id) : [...compared, run.id])}
          />
        );
      },
    },
  ];

  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader
        title={t("研究运行")}
        description={t("登记过的研究问题，以及每次启动策略的过程、结论和证据。")}
        actions={<WithdrawnToggle count={withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />}
      />
      <ResearchQuestions />
      {subject ? null : gone}
      {query.isPending ? <StateView state="loading" detail={t("正在读取运行记录。")} />
        : !runs ? <StateView state="error" title={t("读不到运行记录")} detail={query.error?.message ?? t("接口没有返回内容。")} />
          : !subject ? (
            <ActionableState
              icon={ListMagnifyingGlass}
              title={withdrawn ? t("没有可用的运行") : t("还没有运行")}
              detail={withdrawn ? t("现有 {0} 次运行全部作废，只能用于审计。", withdrawn) : t("在策略实验室启动一次研究，它的进度和结论会出现在这里。")}
              primary={{ label: t("打开策略实验室"), onClick: () => navigate("/strategy") }}
            />
          ) : (
            <>
              <section className="atlas-surface" aria-label={t("运行列表")}>
                <ResultTable label={t("运行列表")} results={listed} columns={columns} name={(run) => run.strategyName} subjectId={subject.id} onSelect={select} />
              </section>
              {compared.length > 1 ? <RunComparisonTable runIds={compared} onClear={() => setCompared([])} /> : null}
              <Chosen>
                {gone}
                <WithdrawnNotice result={subject} action={<Link className="ops-link" to={`/strategy?strategy=${subject.strategyId}`}>{tx("用认证数据重新运行 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>} />
                <Detail key={subject.id} run={subject} />
              </Chosen>
            </>
          )}
    </div>
  );
}
