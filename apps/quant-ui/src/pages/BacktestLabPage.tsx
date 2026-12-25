import { DownloadSimple, Flask } from "@phosphor-icons/react";
import { useNavigate } from "react-router-dom";
import { downloadJson } from "../api/client";
import type { BacktestSummary, EquityPoint } from "../api/types";
import { EquityChart } from "../components/EquityChart";
import { StateView } from "../components/StateView";
import { useApi } from "../hooks/useApi";
import { formatNumber, formatPercent } from "../utils/format";
import { points } from "../vnext/dashboard/GoalInterval";
import { BacktestOrders } from "../vnext/research/BacktestOrders";
import { trustLabel, validationLabel } from "../vnext/research/labels";
import { ResultTable, useSubject, type ResultColumn } from "../vnext/research/ResultTable";
import { judgement, WithdrawnNotice, WithdrawnToggle, countByStanding } from "../vnext/research/standing";
import { ActionableState, TruthNotice, WorkbenchHeader, WorkbenchMetricStrip } from "../vnext/workbench/InstitutionalWorkbench";
import { Fact } from "../vnext/workbench/parts";
import { t, tx } from "../i18n";

/** What the engine recorded as cost; a run without a record is not a free run. */
const COST_BASIS: Record<string, string> = {
  all_fills_explicit_fees_plus_impact_plus_slippage: t("全部成交的费用、冲击和滑点"),
  matched_round_trip_fees_only_pre_fix: t("只算了已平仓交易的费用，不含滑点，偏低"),
};

const drawdown = (run: BacktestSummary): string => formatPercent(run.maxDrawdown === null ? null : -Math.abs(run.maxDrawdown));
const period = (run: BacktestSummary): string => t("{0} 至 {1}", run.startDate ?? t("未知"), run.endDate ?? t("未知"));

function benchmarkName(run: BacktestSummary): string {
  if (!run.benchmark) return t("没有基准");
  if (run.benchmark.mode.startsWith("universe_equal_weight")) return t("全部股票等权");
  return run.benchmark.mode === "unlabelled" ? t("基准没有标注名称") : run.benchmark.mode;
}

/** The equal-weight portfolio of the same experiment: its verdict is measured against this one. */
function controlOf(run: BacktestSummary, runs: BacktestSummary[]): BacktestSummary | undefined {
  const folder = run.preregistration?.sourcePath.replace(/[^/]*$/, ""); // the verdict lies beside the runs it judged
  return run.isReference || !folder ? undefined : runs.find((other) => other.isReference && other.path.startsWith(folder));
}

const columnsFor = (runs: BacktestSummary[]): ResultColumn<BacktestSummary>[] => [
  { header: t("区间"), cell: period },
  { header: t("年化"), numeric: true, cell: (run) => formatPercent(run.annualReturn) },
  { header: t("对照年化"), numeric: true, cell: (run) => { const control = controlOf(run, runs); return control ? formatPercent(control.annualReturn) : run.isReference ? "—" : t("没有对照"); } },
  { header: t("比对照每年多（百分点）"), numeric: true, cell: (run) => (run.preregistration?.excess ? points(run.preregistration.excess.point) : "—") },
  { header: t("最大回撤"), numeric: true, cell: drawdown },
  { header: "Sharpe", numeric: true, cell: (run) => formatNumber(run.sharpe) },
];

/** The question a run answers names it; a run nobody registered has only its folder. */
const titleOf = (run: BacktestSummary): string => (run.isReference ? t("可交易股票的等权组合") : run.title ?? run.name);

function runName(run: BacktestSummary): JSX.Element {
  const title = titleOf(run);
  return <>{title}{title === run.name ? null : <small><code>{run.name}</code></small>}</>;
}

/** The notice above a withdrawn result already says all there is to conclude. */
function Verdict({ run }: { run: BacktestSummary }): JSX.Element | null {
  const experiment = run.preregistration;
  if (run.standing === "withdrawn") return null;
  return (
    <aside className="atlas-surface" aria-label={t("结论")}>
      <header className="atlas-surface-header"><h2>{t("结论")}</h2><small>{judgement(run).label}</small></header>
      <div className="atlas-surface-body">
        <ul className="reason-list">
          {run.standingReasons.map((reason) => <li key={reason}>{reason}</li>)}
          {experiment?.inconclusive ? <li>{t("区间包含 0：数据无法判定有没有超额，不等于证明了没有")}</li> : null}
        </ul>
        {experiment ? (
          <dl className="atlas-facts">
            <Fact label={t("预登记实验")}>{experiment.experiment}</Fact>
            {experiment.criteria.map((item) => (
              <Fact key={item.id} label={item.passed === null ? t("未评估") : item.passed ? t("通过") : t("未通过")}>{item.label}{item.measured ? <small>{item.measured}</small> : null}</Fact>
            ))}
            <Fact label={t("裁决文件")}><code>{experiment.sourcePath}</code></Fact>
          </dl>
        ) : null}
      </div>
    </aside>
  );
}

function Basis({ run }: { run: BacktestSummary }): JSX.Element {
  return (
    <section className="atlas-surface" aria-label={t("口径")}>
      <header className="atlas-surface-header"><h2>{t("口径")}</h2></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts" data-columns="2">
          <Fact label={t("成交时点")}>{run.timingCanonical ? t("信号日的下一个交易日成交") : t("旧的成交时点（有错）")}</Fact>
          <Fact label={t("参考基准，不用于裁决")}>{benchmarkName(run)}{run.benchmark ? <small>{t("年化 {0}。", formatPercent(run.benchmark.annualizedReturn))}{run.benchmark.mode.startsWith("universe_equal_weight") ? t("含当天买不到的股票，也不扣成本，跟它比出来的超额可能偏高。") : ""}</small> : null}</Fact>
          <Fact label={t("成本")}>{run.totalCostBasis ? COST_BASIS[run.totalCostBasis] ?? run.totalCostBasis : t("没有记录成本")}</Fact>
          <Fact label={t("初始资金")}>{run.initialCash === null ? t("未记录") : t("{0} 元", formatNumber(run.initialCash, 0))}</Fact>
          <Fact label={t("持仓数")}>{run.namesHeld === null ? t("未记录") : t("{0} 只", formatNumber(run.namesHeld, 0))}</Fact>
          <Fact label={t("数据可信度")}>{trustLabel(run.trustClass)}<small>{validationLabel(run.validationStatus)}</small></Fact>
          <Fact label={t("产物目录")}><code>{run.path}</code></Fact>
        </dl>
      </div>
    </section>
  );
}

function BacktestDetail({ run, control }: { run: BacktestSummary; control?: BacktestSummary }): JSX.Element {
  const equity = useApi<EquityPoint[]>(["backtest-equity", run.id], run.capabilities.equity ? `/backtests/${run.id}/equity` : null);
  const withdrawn = run.standing === "withdrawn";
  const excess = run.preregistration?.excess;
  const orders = run.tradeCount === null ? "" : t("{0} 笔交易", formatNumber(run.tradeCount, 0));
  return (
    <>
      <div data-withdrawn={withdrawn}>
        <WorkbenchMetricStrip metrics={[
          { label: t("年化收益"), value: formatPercent(run.annualReturn), detail: t("总收益 {0}", formatPercent(run.totalReturn)) },
          excess
            ? { label: t("比等权对照每年多"), value: t("{0} 个百分点", points(excess.point)), detail: control ? t("对照 {0}，裁决以它为准", formatPercent(control.annualReturn)) : undefined }
            : { label: t("参考基准年化"), value: formatPercent(run.benchmark?.annualizedReturn), detail: benchmarkName(run) },
          { label: t("最大回撤"), value: drawdown(run), detail: run.calmar === null ? undefined : `Calmar ${formatNumber(run.calmar)}` },
          { label: "Sharpe", value: formatNumber(run.sharpe), detail: t("年化，未按试验次数校正") },
          { label: t("日均换手"), value: run.turnover === null ? t("未记录") : formatPercent(run.turnover), detail: orders || undefined },
          { label: t("总成本（元）"), value: run.totalCost === null ? t("未记录") : formatNumber(run.totalCost, 0), detail: run.slippageCost === null ? undefined : t("其中滑点 {0}", formatNumber(run.slippageCost, 0)) },
        ]} />
      </div>
      <div className="atlas-split">
        <Verdict run={run} />
        <div className="atlas-stack">
          <section className="atlas-surface" aria-labelledby="backtest-nav-title">
            <header className="atlas-surface-header"><h2 id="backtest-nav-title">{t("净值与回撤{0}", withdrawn ? t("（作废）") : "")}</h2><small>{period(run)}</small></header>
            <div className="atlas-surface-body">
              {!run.capabilities.equity ? <StateView state="empty" title={t("没有净值序列")} detail={t("这次回测没有保存 nav.csv，不从成交倒推。")} />
                : equity.isPending ? <StateView state="loading" detail={t("正在读取净值。")} />
                  : equity.data?.data.length ? <EquityChart points={equity.data.data} withdrawn={withdrawn} />
                    : <StateView state="error" title={t("读不到净值")} detail={equity.error?.message ?? t("净值文件是空的。")} />}
            </div>
          </section>
          <Basis run={run} />
          {run.capabilities.trades ? <BacktestOrders key={run.id} backtestId={run.id} /> : null}
        </div>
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
        title={t("回测")}
        description={t("默认只列出成交时点、数据和评估窗口都有效的回测。")}
        actions={<>{toggle}{subject ? <button type="button" onClick={() => downloadJson(`${subject.name.replaceAll("/", "_")}.json`, subject)}>{tx("{0}导出记录", <DownloadSimple size={14} aria-hidden="true" />)}</button> : null}</>}
      />
      {missing ? <TruthNotice tone="warning">{t("链接指定的回测 {0} 不存在。{1}", missing, subject ? t("下面是 {0}。", titleOf(subject)) : "")}</TruthNotice> : null}
      {query.isPending ? <StateView state="loading" detail={t("正在读取回测目录。")} />
        : !runs ? <StateView state="error" title={t("读不到回测")} detail={query.error?.message ?? t("接口没有返回内容。")} />
          : !subject ? (
            <ActionableState
              icon={Flask}
              title={withdrawn ? t("没有可用的回测") : t("还没有回测")}
              detail={withdrawn ? t("现有 {0} 个回测全部作废，只能用于审计。", withdrawn) : t("从策略实验室提交一次回测，结果会出现在这里。")}
              primary={{ label: t("打开策略实验室"), onClick: () => navigate("/strategy") }}
            />
          ) : (
            <>
              <section className="atlas-surface" aria-label={t("回测列表")}>
                <ResultTable label={t("回测列表")} results={listed} columns={columnsFor(runs)} name={runName} subjectId={subject.id} onSelect={select} />
              </section>
              <WithdrawnNotice result={subject} />
              <BacktestDetail run={subject} control={controlOf(subject, runs)} />
            </>
          )}
    </div>
  );
}
