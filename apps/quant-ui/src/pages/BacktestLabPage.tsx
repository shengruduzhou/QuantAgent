import type { ReactNode } from "react";
import { DownloadSimple, Flask } from "@phosphor-icons/react";
import { useNavigate } from "react-router-dom";
import { downloadJson } from "../api/client";
import type { BacktestSummary, EquityPoint } from "../api/types";
import { EquityChart } from "../components/EquityChart";
import { StateView } from "../components/StateView";
import { useApi } from "../hooks/useApi";
import { formatCompact, formatNumber, formatPercent } from "../utils/format";
import { BacktestOrders } from "../vnext/research/BacktestOrders";
import { trustLabel, validationLabel } from "../vnext/research/labels";
import { ResultTable, useSubject, type ResultColumn } from "../vnext/research/ResultTable";
import { STANDING, WithdrawnNotice, WithdrawnToggle, countByStanding } from "../vnext/research/standing";
import { ActionableState, TruthNotice, WorkbenchHeader, WorkbenchMetricStrip } from "../vnext/workbench/InstitutionalWorkbench";

/** What the engine recorded as cost; a run without a record is not a free run. */
const COST_BASIS: Record<string, string> = {
  all_fills_explicit_fees_plus_impact_plus_slippage: "全部成交的费用、冲击和滑点",
  matched_round_trip_fees_only_pre_fix: "只算了已平仓交易的费用，不含滑点，偏低",
};

const drawdown = (run: BacktestSummary): string => formatPercent(run.maxDrawdown === null ? null : -Math.abs(run.maxDrawdown));
const period = (run: BacktestSummary): string => `${run.startDate ?? "未知"} 至 ${run.endDate ?? "未知"}`;

function benchmarkName(run: BacktestSummary): string {
  if (!run.benchmark) return "没有基准";
  if (run.benchmark.mode.startsWith("universe_equal_weight")) return "全部股票等权";
  return run.benchmark.mode === "unlabelled" ? "基准没有标注名称" : run.benchmark.mode;
}

const COLUMNS: ResultColumn<BacktestSummary>[] = [
  { header: "区间", cell: period },
  { header: "年化", numeric: true, cell: (run) => formatPercent(run.annualReturn) },
  { header: "基准年化", numeric: true, cell: (run) => formatPercent(run.benchmark?.annualizedReturn) },
  { header: "最大回撤", numeric: true, cell: drawdown },
  { header: "Sharpe", numeric: true, cell: (run) => formatNumber(run.sharpe) },
];

function runName(run: BacktestSummary): JSX.Element {
  return <>{run.name}{run.isReference ? <span className="atlas-chip" data-tone="control">等权对照</span> : null}</>;
}

function Fact({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}

function BacktestFacts({ run }: { run: BacktestSummary }): JSX.Element {
  const experiment = run.preregistration;
  return (
    <aside className="atlas-stack" aria-label="回测证据">
      <section className="atlas-surface" data-rail={run.standing === "withdrawn" ? "danger" : undefined}>
        <header className="atlas-surface-header"><h3>结论</h3><small>{STANDING[run.standing].label}</small></header>
        <div className="atlas-surface-body">
          <ul className="reason-list">{run.standingReasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>
          {experiment ? (
            <dl className="atlas-facts">
              <Fact label="预登记实验">{experiment.experiment}</Fact>
              {experiment.criteria.map((item) => (
                <Fact key={item.id} label={item.passed === null ? "未评估" : item.passed ? "通过" : "未通过"}>
                  <code>{item.id}</code>
                  {item.estimate === null ? null : <small>估计 {formatNumber(item.estimate, 4)}{item.interval ? `，95% 区间 ${formatNumber(item.interval[0], 4)} 到 ${formatNumber(item.interval[1], 4)}` : ""}</small>}
                </Fact>
              ))}
            </dl>
          ) : null}
        </div>
      </section>
      <section className="atlas-surface">
        <header className="atlas-surface-header"><h3>口径</h3></header>
        <div className="atlas-surface-body">
          <dl className="atlas-facts">
            <Fact label="成交时点">{run.timingCanonical ? "信号日的下一个交易日成交" : "修复前的时钟"}</Fact>
            <Fact label="基准">{benchmarkName(run)}{run.benchmark?.mode.startsWith("universe_equal_weight") ? <small>含当天买不到的股票，也不扣成本，跟它比出来的超额可能偏高。</small> : null}</Fact>
            <Fact label="成本">{run.totalCostBasis ? COST_BASIS[run.totalCostBasis] ?? run.totalCostBasis : "没有记录成本"}</Fact>
            <Fact label="初始资金">{run.initialCash === null ? "未记录" : `${formatCompact(run.initialCash)} 元`}</Fact>
            <Fact label="持仓数">{run.namesHeld === null ? "未记录" : `${formatNumber(run.namesHeld, 0)} 只`}</Fact>
            <Fact label="数据可信度">{trustLabel(run.trustClass)}<small>{validationLabel(run.validationStatus)}</small></Fact>
            <Fact label="产物目录"><code>{run.path}</code></Fact>
            {experiment ? <Fact label="裁决文件"><code>{experiment.sourcePath}</code></Fact> : null}
          </dl>
        </div>
      </section>
    </aside>
  );
}

function BacktestDetail({ run }: { run: BacktestSummary }): JSX.Element {
  const equity = useApi<EquityPoint[]>(["backtest-equity", run.id], run.capabilities.equity ? `/backtests/${run.id}/equity` : null);
  const withdrawn = run.standing === "withdrawn";
  const orders = run.tradeCount === null ? "" : `${formatNumber(run.tradeCount, 0)} 笔交易`;
  return (
    <>
      <div data-withdrawn={withdrawn}>
        <WorkbenchMetricStrip metrics={[
          { label: "年化收益", value: formatPercent(run.annualReturn), detail: `总收益 ${formatPercent(run.totalReturn)}` },
          { label: "基准年化", value: formatPercent(run.benchmark?.annualizedReturn), detail: benchmarkName(run) },
          { label: "最大回撤", value: drawdown(run), detail: run.calmar === null ? undefined : `Calmar ${formatNumber(run.calmar)}` },
          { label: "Sharpe", value: formatNumber(run.sharpe), detail: "年化，未按试验次数校正" },
          { label: "日均换手", value: run.turnover === null ? "未记录" : formatPercent(run.turnover), detail: orders || undefined },
          { label: "总成本（元）", value: run.totalCost === null ? "未记录" : formatCompact(run.totalCost), detail: run.slippageCost === null ? undefined : `其中滑点 ${formatCompact(run.slippageCost)}` },
        ]} />
      </div>
      <div className="atlas-split">
        <div className="atlas-stack">
          <section className="atlas-surface" aria-labelledby="backtest-nav-title">
            <header className="atlas-surface-header"><h3 id="backtest-nav-title">净值与回撤{withdrawn ? "（作废）" : ""}</h3><small>{period(run)}</small></header>
            <div className="atlas-surface-body">
              {!run.capabilities.equity ? <StateView state="empty" title="没有净值序列" detail="这次回测没有保存 nav.csv，不从成交倒推。" />
                : equity.isPending ? <StateView state="loading" detail="正在读取净值。" />
                  : equity.data?.data.length ? <EquityChart points={equity.data.data} withdrawn={withdrawn} />
                    : <StateView state="error" title="读不到净值" detail={equity.error?.message ?? "净值文件是空的。"} />}
            </div>
          </section>
          {run.capabilities.trades ? <BacktestOrders key={run.id} backtestId={run.id} /> : null}
        </div>
        <BacktestFacts run={run} />
      </div>
    </>
  );
}

export function BacktestLabPage(): JSX.Element {
  const navigate = useNavigate();
  const query = useApi<BacktestSummary[]>(["backtests"], "/backtests");
  const runs = query.data?.data;
  const { subject, listed, missing, select, showWithdrawn, setShowWithdrawn } = useSubject(runs, ["run", "backtestId"], (run) => !run.isReference);
  const withdrawn = countByStanding(runs ?? []).withdrawn;
  const toggle = <WithdrawnToggle count={withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />;

  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader
        eyebrow="研究结果"
        title="回测"
        description="默认只列出成交时点、数据和评估窗口都有效的回测。"
        actions={<>{toggle}{subject ? <button type="button" onClick={() => downloadJson(`${subject.name.replaceAll("/", "_")}.json`, subject)}><DownloadSimple size={14} aria-hidden="true" />导出记录</button> : null}</>}
      />
      {query.isPending ? <StateView state="loading" detail="正在读取回测目录。" />
        : !runs ? <StateView state="error" title="读不到回测" detail={query.error?.message ?? "接口没有返回内容。"} />
          : !subject ? (
            <ActionableState
              icon={Flask}
              title={withdrawn ? "没有可用的回测" : "还没有回测"}
              detail={withdrawn ? `现有 ${withdrawn} 个回测全部作废，只能用于审计。` : "从策略实验室提交一次回测，结果会出现在这里。"}
              primary={{ label: "打开策略实验室", onClick: () => navigate("/strategy") }}
            />
          ) : (
            <>
              {missing ? <TruthNotice tone="warning">链接指定的回测 {missing} 不存在。下面是 {subject.name}。</TruthNotice> : null}
              <section className="atlas-surface" aria-label="回测列表">
                <ResultTable label="回测列表" results={listed} columns={COLUMNS} name={runName} subjectId={subject.id} onSelect={select} />
              </section>
              <WithdrawnNotice result={subject} />
              <BacktestDetail run={subject} />
            </>
          )}
    </div>
  );
}
