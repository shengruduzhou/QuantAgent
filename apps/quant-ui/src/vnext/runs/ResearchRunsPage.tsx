import { useMemo, useState, type ReactNode } from "react";
import { ArrowRight, ListMagnifyingGlass } from "@phosphor-icons/react";
import { Link, useNavigate } from "react-router-dom";
import type { JobSummary, JudgedRun, RunResult, StrategyRunDetail } from "../../api/types";
import { EquityChart } from "../../components/EquityChart";
import { StateView } from "../../components/StateView";
import { isActive, jobProgress, jobStatus } from "../../domain/jobs";
import { useApi } from "../../hooks/useApi";
import { useJobStream } from "../../hooks/useJobStream";
import { chinaTime, formatBytes, formatDuration, formatNumber, formatPercent } from "../../utils/format";
import { JobControls } from "../operations/JobControls";
import { ResultTable, useSubject, type ResultColumn } from "../research/ResultTable";
import { WithdrawnNotice, WithdrawnToggle, countByStanding } from "../research/standing";
import { ActionableState, TruthNotice, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { Fact, ScrollTable } from "../workbench/parts";
import { COMPARISON_LIMIT, OUTCOME, RunComparisonTable } from "./RunComparisonTable";

type Run = JudgedRun & { id: string };

/** A stage may be silent for a while; ten minutes is worth a look, not a verdict. */
const QUIET_SECONDS = 600;

const count = (value: number | null): string => (value === null ? "未记录" : formatNumber(value, 0));

function Figure({ children }: { children: ReactNode }): JSX.Element {
  return <span className="atlas-figure">{children}</span>;
}

function JobChip({ job }: { job: JobSummary | null | undefined }): JSX.Element {
  if (!job) return <span className="atlas-chip" data-tone="warning">任务记录已删除</span>;
  const { label, tone } = jobStatus(job.status);
  return <span className="atlas-chip" data-tone={tone}>{label}{isActive(job) ? ` ${jobProgress(job)}` : ""}</span>;
}

function Progress({ job, lines, streamError }: { job: JobSummary; lines: string[]; streamError: string }): JSX.Element {
  const quiet = job.lastOutputAt ? (Date.now() - new Date(job.lastOutputAt).getTime()) / 1000 : null;
  return (
    <section className="atlas-surface" data-rail="live" aria-label="进度">
      <header className="atlas-surface-header"><h3>进度</h3><small>{jobProgress(job)}</small></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts" data-columns="2">
          <Fact label="当前阶段">{job.stages?.at(-1)?.label ?? job.stage ?? "还没有开始"}</Fact>
          <Fact label="已用时间">{formatDuration(job.elapsedSeconds)}</Fact>
          <Fact label="最近输出">{quiet === null ? "还没有输出" : `${formatDuration(quiet)}前`}{quiet !== null && quiet > QUIET_SECONDS ? <small>很久没有输出，请确认任务还在推进。</small> : null}</Fact>
          <Fact label="资源">{job.resources?.cpuPercent == null ? "没有采样" : `CPU ${formatNumber(job.resources.cpuPercent, 0)}%，内存 ${formatBytes(job.resources.rssBytes)}`}<small>{job.resources?.gpuMemoryMiB ? `显存 ${formatNumber(job.resources.gpuMemoryMiB, 0)} MiB` : "没有占用显存"}</small></Fact>
        </dl>
        {job.adopted ? <TruthNotice>服务重启后重新接管了这个任务。进程没有中断，进度来自它自己写的日志。</TruthNotice> : null}
        <pre className="log-view" tabIndex={0} aria-label="实时日志">{streamError || (lines.length ? lines.slice(-200).join("\n") : "等待输出。")}</pre>
      </div>
    </section>
  );
}

function Failure({ job }: { job: JobSummary }): JSX.Element | null {
  const failure = job.failure;
  if (!failure) return null;
  return (
    <section className="atlas-surface" data-rail="danger" aria-label="失败原因">
      <header className="atlas-surface-header"><h3>{failure.title}</h3><small>{failure.exitCode == null ? "退出码未知" : `退出码 ${failure.exitCode}`}</small></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts">
          <Fact label="下一步">{failure.remediation}</Fact>
          <Fact label="依据"><code>{failure.detail}</code></Fact>
        </dl>
        {job.exitStatusObserved === false ? <TruthNotice tone="warning">没有观测到退出码，不能断定它是完成还是中断。上面的判断只依据日志。</TruthNotice> : null}
        {failure.logTail.length ? <details><summary>日志最后 {failure.logTail.length} 行</summary><pre className="log-view" tabIndex={0}>{failure.logTail.join("\n")}</pre></details> : null}
      </div>
    </section>
  );
}

function Checks({ acceptance }: { acceptance: NonNullable<RunResult["acceptance"]> }): JSX.Element {
  return (
    <section className="atlas-surface" aria-label="验收检查">
      <header className="atlas-surface-header"><h3>验收检查</h3><small>{acceptance.passedCount} / {acceptance.totalCount} 通过</small></header>
      <ScrollTable label="验收检查">
        <thead><tr><th scope="col">检查</th><th scope="col">实测</th><th scope="col">要求</th><th scope="col">结果</th></tr></thead>
        <tbody>
          {acceptance.gates.map((gate) => (
            <tr key={gate.name}>
              <th scope="row">{gate.label}</th>
              <td>{gate.outcome === "not_required" ? "" : gate.measured}</td>
              <td>{gate.requirement}</td>
              <td><span className="atlas-chip" data-tone={OUTCOME[gate.outcome].tone}>{OUTCOME[gate.outcome].label}</span></td>
            </tr>
          ))}
        </tbody>
      </ScrollTable>
    </section>
  );
}

function Measurements({ result, withdrawn }: { result: RunResult; withdrawn: boolean }): JSX.Element | null {
  const { training, governance, backtest } = result;
  if (!training && !governance && !backtest) return null;
  return (
    <section className="atlas-surface" aria-label="实测结果" data-withdrawn={withdrawn}>
      <header className="atlas-surface-header"><h3>实测结果{withdrawn ? "（作废）" : ""}</h3>{training?.dataRange.start ? <small>{training.dataRange.start} 至 {training.dataRange.end}</small> : null}</header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts" data-columns="2">
          {backtest ? <Fact label="扣成本后收益"><Figure>{formatPercent(backtest.totalReturn)}</Figure><small>最终留出段，{backtest.navPoints} 个交易日</small></Fact> : null}
          {backtest ? <Fact label="最大回撤"><Figure>{formatPercent(backtest.maxDrawdown)}</Figure></Fact> : null}
          {backtest ? <Fact label="成交"><Figure>{count(backtest.orderCount)}</Figure> 笔<small>另有 {count(backtest.skippedOrderCount)} 笔被 T+1、涨跌停、停牌、整手或成交量上限拦下</small></Fact> : null}
          {training ? <Fact label="Rank IC 均值"><Figure>{formatNumber(training.rankIcMean, 4)}</Figure><small>{training.horizons.length ? `${training.horizons.join("、")} 天周期平均，` : ""}{count(training.foldCount)} 折，{count(training.featureCount)} 个特征</small></Fact> : null}
          {training ? <Fact label="命中率"><Figure>{formatPercent(training.hitRate)}</Figure><small>{count(training.evaluatedDays)} 个评估交易日</small></Fact> : null}
          {governance ? <Fact label="过拟合概率（PBO）"><Figure>{formatNumber(governance.pbo, 3)}</Figure><small>累计 {count(governance.cumulativeTrials)} 次试验，{count(governance.observedDays)} 个交易日</small></Fact> : null}
          {governance ? <Fact label="DSR"><Figure>{formatNumber(governance.dsrProbability, 3)}</Figure><small>按试验次数校正后的 Sharpe 概率</small></Fact> : null}
          {governance ? <Fact label="SPA 检验 p 值"><Figure>{formatNumber(governance.spaPValue, 3)}</Figure></Fact> : null}
        </dl>
        {training?.sampleWarning ? <TruthNotice tone="warning">{training.sampleWarning}</TruthNotice> : null}
        {backtest?.nav.length ? <EquityChart points={backtest.nav} withdrawn={withdrawn} /> : null}
      </div>
    </section>
  );
}

function Candidates({ candidates, withdrawn }: { candidates: NonNullable<RunResult["candidates"]>; withdrawn: boolean }): JSX.Element {
  return (
    <section className="atlas-surface" aria-label="候选组合" data-withdrawn={withdrawn}>
      <header className="atlas-surface-header"><h3>候选组合{withdrawn ? "（作废）" : ""}</h3><small>只用早期数据挑选，每一组都计入试验次数</small></header>
      <ScrollTable label="候选组合">
        <thead><tr><th scope="col">组合</th><th scope="col" className="num">扣成本后收益</th><th scope="col" className="num">年化</th><th scope="col" className="num">最大回撤</th><th scope="col" className="num">Sharpe</th><th scope="col" className="num">成交笔数</th></tr></thead>
        <tbody>
          {candidates.map((candidate) => (
            <tr key={candidate.id}>
              <th scope="row"><span className="atlas-row">{candidate.name}{candidate.selected ? <span className="atlas-chip" data-tone="primary">入选</span> : null}</span></th>
              <td className="num">{formatPercent(candidate.netReturnAfterCosts)}</td>
              <td className="num">{formatPercent(candidate.annualisedReturn)}</td>
              <td className="num">{formatPercent(candidate.maxDrawdown)}</td>
              <td className="num">{formatNumber(candidate.sharpe)}</td>
              <td className="num">{count(candidate.tradeCount)}</td>
            </tr>
          ))}
        </tbody>
      </ScrollTable>
    </section>
  );
}

function Verdict({ run, job, result }: { run: Run; job: JobSummary | null; result: RunResult | undefined }): JSX.Element {
  const { headline, reasons, remediation } = run.conclusion;
  return (
    <aside className="atlas-stack">
      <section className="atlas-surface" data-rail={run.standing === "withdrawn" ? "danger" : undefined} aria-label="结论">
        <header className="atlas-surface-header"><h3>{run.standing === "withdrawn" ? "当时的结论" : "结论"}</h3><JobChip job={job} /></header>
        <div className="atlas-surface-body">
          <p><strong>{headline}</strong></p>
          {reasons.length ? <ul className="reason-list">{reasons.map((reason) => <li key={reason}>{reason}</li>)}</ul> : null}
          <dl className="atlas-facts">
            {remediation && run.standing !== "withdrawn" ? <Fact label="下一步">{remediation}</Fact> : null}
            <Fact label="策略">{run.strategyName}<small>版本 {run.strategyVersion}</small></Fact>
            <Fact label="启动时间">{chinaTime(run.createdAt) ?? "未知"}{run.attempts > 1 ? <small>第 {run.attempts} 次尝试</small> : null}</Fact>
            <Fact label="耗时">{formatDuration(job?.elapsedSeconds)}</Fact>
            <Fact label="目录"><code>{run.outputDir}</code>{result?.artifacts ? <small>{result.artifacts.count} 个文件，{formatBytes(result.artifacts.sizeBytes)}</small> : null}</Fact>
          </dl>
          {job ? <div className="atlas-row"><JobControls job={job} /></div> : null}
          <Link className="ops-link" to={`/council?run=${run.runId}`}>查看议事会审查 <ArrowRight size={12} aria-hidden="true" /></Link>
          <Link className="ops-link" to={`/runtime?query=${encodeURIComponent(run.outputDir)}`}>打开产物文件 <ArrowRight size={12} aria-hidden="true" /></Link>
        </div>
      </section>
      {result?.stages.some((stage) => !stage.present) ? (
        <section className="atlas-surface" aria-label="阶段">
          <header className="atlas-surface-header"><h3>阶段</h3><small>以写出的文件为准</small></header>
          <div className="atlas-surface-body">
            <dl className="atlas-facts">
              {result.stages.map((stage) => (
                <Fact key={stage.id} label={stage.label}>{stage.present ? `完成，${formatBytes(stage.sizeBytes)}` : job?.stages?.some((item) => item.id === stage.id && item.status === "running") ? "进行中" : "没有产物"}</Fact>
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
  const job = stream.job ?? detail.data?.data.job ?? run.job ?? null;
  const result = detail.data?.data.result;
  const withdrawn = run.standing === "withdrawn";
  return (
    <div className="atlas-split">
      <Verdict run={run} job={job} result={result} />
      <div className="atlas-stack">
        {job && isActive(job) ? <Progress job={job} lines={stream.lines} streamError={stream.error} /> : null}
        {job ? <Failure job={job} /> : null}
        {!result ? <StateView state={detail.isPending ? "loading" : "error"} detail={detail.error?.message ?? "正在读取这次运行的产物。"} /> : (
          <>
            {result.acceptance ? <Checks acceptance={result.acceptance} /> : null}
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

  const columns: ResultColumn<Run>[] = [
    { header: "任务", cell: (run) => <JobChip job={run.job} /> },
    { header: "启动时间", cell: (run) => chinaTime(run.createdAt) ?? "未知" },
    { header: "耗时", numeric: true, fact: true, cell: (run) => formatDuration(run.job?.elapsedSeconds) },
    { header: "运行结果", cell: (run) => run.conclusion.headline },
    {
      header: "对比",
      cell: (run) => {
        const checked = compared.includes(run.id);
        return (
          <input
            type="checkbox"
            aria-label={`对比 ${run.strategyName}，${chinaTime(run.createdAt) ?? run.id}`}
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
        eyebrow="研究结果"
        title="研究运行"
        description="每次启动策略的过程、结论和证据。结论只来自这次运行自己写出的文件。"
        actions={<WithdrawnToggle count={withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />}
      />
      {missing ? <TruthNotice tone="warning">链接指定的运行 {missing} 不存在。{subject ? `下面是 ${subject.strategyName}。` : ""}</TruthNotice> : null}
      {query.isPending ? <StateView state="loading" detail="正在读取运行记录。" />
        : !runs ? <StateView state="error" title="读不到运行记录" detail={query.error?.message ?? "接口没有返回内容。"} />
          : !subject ? (
            <ActionableState
              icon={ListMagnifyingGlass}
              title={withdrawn ? "没有可用的运行" : "还没有运行"}
              detail={withdrawn ? `现有 ${withdrawn} 次运行全部作废，只能用于审计。` : "在策略实验室启动一次研究，它的进度和结论会出现在这里。"}
              primary={{ label: "打开策略实验室", onClick: () => navigate("/strategy") }}
            />
          ) : (
            <>
              <section className="atlas-surface" aria-label="运行列表">
                <ResultTable label="运行列表" results={listed} columns={columns} name={(run) => run.strategyName} subjectId={subject.id} onSelect={select} />
              </section>
              {compared.length > 1 ? <RunComparisonTable runIds={compared} onClear={() => setCompared([])} /> : null}
              <WithdrawnNotice result={subject} action={<Link className="ops-link" to={`/strategy?strategy=${subject.strategyId}`}>用认证数据重新运行 <ArrowRight size={12} aria-hidden="true" /></Link>} />
              <Detail key={subject.id} run={subject} />
            </>
          )}
    </div>
  );
}
