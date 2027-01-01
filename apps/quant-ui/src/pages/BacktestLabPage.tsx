import { useMemo } from "react";
import { DownloadSimple, Flask } from "@phosphor-icons/react";
import type { UseQueryResult } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { downloadJson } from "../api/client";
import { goalFor, useRegister } from "../api/register";
import { countLine, doNotQuoteAlone } from "../vnext/factors/judged";
import { MODEL, useModelResult } from "../vnext/factors/modelState";
import type { ApiResponse, BacktestSummary, EquityPoint } from "../api/types";
import { EquityChart } from "../components/EquityChart";
import { StateView } from "../components/StateView";
import { untilIndexed, useApi } from "../hooks/useApi";
import { formatNumber, formatPercent } from "../utils/format";
import { GoalInterval, goalSentence, points as signed } from "../vnext/dashboard/GoalInterval";
import { StateIcon } from "../vnext/operations/StateIcon";
import { AgainstIndexes } from "../vnext/research/AgainstIndexes";
import { BacktestOrders } from "../vnext/research/BacktestOrders";
import { trustLabel, validationLabel } from "../vnext/research/labels";
import { Chosen, ResultTable, useSubject } from "../vnext/research/ResultTable";
import { judgement, sentences, WithdrawnNotice, WithdrawnToggle, countByStanding, unfinished } from "../vnext/research/standing";
import type { Column } from "../vnext/workbench/DataTable";
import { ActionableState, TruthNotice, WorkbenchHeader, WorkbenchMetricStrip } from "../vnext/workbench/InstitutionalWorkbench";
import { Fact, Path } from "../vnext/workbench/parts";
import { gap, t, tx } from "../i18n";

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

/** What a reader gets who subtracts the two annualised returns, where the registered measure is another one: they are compounded, it is not. */
function plainDifference(run: BacktestSummary, control: BacktestSummary | undefined): string | null {
  const point = run.preregistration?.excess?.point;
  if (point === undefined || run.annualReturn === null || !control || control.annualReturn === null) return null;
  const plain = (run.annualReturn - control.annualReturn) * 100;
  return Math.abs(plain - point) < 0.01 ? null : signed(plain);
}

const registeredMeasure = (plain: string): string => t("登记的算法；年化相减是 {0}", plain);

const columnsFor = (runs: BacktestSummary[]): Array<Column<BacktestSummary>> => [
  { header: t("区间"), short: true, minor: true, cell: period },
  { header: t("年化"), numeric: true, cell: (run) => formatPercent(run.annualReturn) },
  { header: t("对照年化"), numeric: true, cell: (run) => { const control = controlOf(run, runs); return control ? formatPercent(control.annualReturn) : run.isReference ? "—" : t("没有对照"); } },
  { header: t("比对照每年多（百分点）"), numeric: true, cell: (run) => {
    const plain = plainDifference(run, controlOf(run, runs));
    return run.preregistration?.excess ? <>{signed(run.preregistration.excess.point)}{plain ? <small>{registeredMeasure(plain)}</small> : null}</> : "—";
  } },
  { header: t("最大回撤"), numeric: true, cell: drawdown },
  { header: "Sharpe", numeric: true, cell: (run) => formatNumber(run.sharpe) },
];

/** The question a run answers names it; a run nobody registered has only its folder. */
const titleOf = (run: BacktestSummary): string => run.title ?? run.name;

const folderOf = (run: BacktestSummary): JSX.Element | null => (titleOf(run) === run.name ? null : <Path>{run.name}</Path>);

const RULE = {
  missed: { label: t("没达到"), tone: "danger" },
  open: { label: t("未评估"), tone: "neutral" },
  met: { label: t("达到"), tone: "success" },
} as const;
const ruleState = (passed: boolean | null): keyof typeof RULE => (passed === null ? "open" : passed ? "met" : "missed");
const MISSED_FIRST = Object.keys(RULE);

/** The answer comes first: the verdict, how far the strategy came from its control, and which registered rules it missed. */
function Verdict({ run }: { run: BacktestSummary }): JSX.Element | null {
  const register = useRegister().data?.data;
  const hybrid = useModelResult().data?.data;
  if (run.standing === "withdrawn") return null; // the notice above says all there is to conclude
  const asked = register?.questions?.find(({ id }) => id === run.preregistration?.experiment);
  // Where the figure is the registered measure, the goal is judged on something else and the page says so; where it is the
  // difference of the yearly growth itself, there is nothing to say.
  const goal = run.preregistration?.measure ? goalFor(register, asked) : null;
  const warning = run.preregistration?.experiment === MODEL && hybrid?.state === "published" ? doNotQuoteAlone(hybrid) : null;
  const { label, tone } = judgement(run);
  const { excess, inconclusive, criteria = [] } = run.preregistration ?? {};
  return (
    <section className="atlas-surface verdict-strip" aria-label={t("结论")}>
      <div>
        <strong className="verdict-word" data-tone={tone}>{label}</strong>
        <h2>{titleOf(run)}</h2>
        {run.conclusion ? <p>{run.conclusion}</p> : <>
          {excess ? <p>{t("比等权对照每年 {0} 个百分点，95% 区间 {1} 到 {2}。", signed(excess.point), signed(excess.low), signed(excess.high))}</p> : null}
          <p>{inconclusive ? t("区间包含 0：数据无法判定有没有超额，不等于证明了没有。") : sentences(run.standingReasons)}</p>
        </>}
        {criteria.some(({ id }) => id === "growth_10_above") ? <p><strong>{countLine(criteria)}</strong></p> : null}
        {warning ? <p><strong>{warning}</strong></p> : null}
      </div>
      {excess ? <div><GoalInterval excess={excess} />{goal === null ? null : <p className="atlas-note">{goalSentence(goal)}</p>}</div> : null}
      {criteria.length ? (
        <ul className="rule-chips" aria-label={t("预先登记的标准")}>
          {[...criteria].sort((left, right) => MISSED_FIRST.indexOf(ruleState(left.passed)) - MISSED_FIRST.indexOf(ruleState(right.passed))).map((rule) => {
            const state = RULE[ruleState(rule.passed)];
            return <li key={rule.id}><span className="ops-state" data-tone={state.tone}><StateIcon tone={state.tone} />{state.label}</span><span>{rule.label}{rule.measured ? <small>{rule.measured}</small> : null}</span></li>;
          })}
        </ul>
      ) : null}
    </section>
  );
}

function Basis({ run }: { run: BacktestSummary }): JSX.Element {
  const names = run.namesPerSignal;
  return (
    <section className="atlas-surface" aria-label={t("口径")}>
      <header className="atlas-surface-header"><h2>{t("口径")}</h2></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts" data-columns="2">
          <Fact label={t("成交时点")}>{run.timingCanonical ? t("信号日的下一个交易日成交") : t("旧的成交时点（有错）")}</Fact>
          <Fact label={t("参考基准，不用于裁决")}>{benchmarkName(run)}{run.benchmark ? <small>{run.benchmark.mode.startsWith("universe_equal_weight") ? t("年化 {0}。含当天买不到的股票，也不扣成本，实际做不到，只作参考。", formatPercent(run.benchmark.annualizedReturn)) : t("年化 {0}。", formatPercent(run.benchmark.annualizedReturn))}</small> : null}</Fact>
          <Fact label={t("成本")}>{run.totalCostBasis ? COST_BASIS[run.totalCostBasis] ?? run.totalCostBasis : t("没有记录成本")}</Fact>
          <Fact label={t("初始资金")}>{run.initialCash === null ? t("未记录") : t("{0} 元", formatNumber(run.initialCash, 0))}</Fact>
          <Fact label={t("持仓数")}>{names ? t("每个信号日的名单平均 {0} 只，最少 {1}，最多 {2}", ...[names.average, names.fewest, names.most].map((count) => formatNumber(count, 0))) : run.namesHeld === null ? t("未记录") : t("{0} 只", formatNumber(run.namesHeld, 0))}</Fact>
          <Fact label={t("数据可信度")}>{trustLabel(run.trustClass)}{run.trustNote ? <p>{t("{0}。", run.trustNote)}</p> : null}<small>{validationLabel(run.validationStatus)}</small></Fact>
          {run.preregistration ? <Fact label={t("要回答的问题")}>{run.title ?? t("登记里没有写这个问题")}<small><code>{run.preregistration.experiment}</code> <Path>{run.preregistration.sourcePath}</Path></small></Fact> : null}
          <Fact label={t("产物目录")}><Path>{run.path}</Path></Fact>
        </dl>
      </div>
    </section>
  );
}

const useEquity = (run: BacktestSummary | undefined): UseQueryResult<ApiResponse<EquityPoint[]>, Error> =>
  useApi<EquityPoint[]>(["backtest-equity", run?.id], run?.capabilities.equity ? `/backtests/${run.id}/equity` : null);

function BacktestDetail({ run, control }: { run: BacktestSummary; control?: BacktestSummary }): JSX.Element {
  const equity = useEquity(run);
  const own = useEquity(control);
  // The chart compares with what the verdict compares with; the reference in the file is only for runs that have no control.
  const points = useMemo(() => {
    if (!control) return equity.data?.data;
    const nav = new Map(own.data?.data?.map((point) => [point.datetime, point.nav]));
    return equity.data?.data?.map((point) => ({ ...point, benchmarkNav: nav.get(point.datetime) ?? null }));
  }, [control, equity.data, own.data]);
  const withdrawn = run.standing === "withdrawn";
  const { excess, measure } = run.preregistration ?? {};
  const plain = plainDifference(run, control);
  // A round of the factor study is judged on two things: its interval on this figure, its goal of 10 on the yearly growth.
  const two = run.preregistration?.criteria?.some(({ id }) => id === "growth_10_above");
  const against = control ? (two ? t("对照 {0}。区间条件看上面的“每年多”，10 点目标看两个年化收益之差", formatPercent(control.annualReturn)) : t("对照 {0}，裁决以它为准", formatPercent(control.annualReturn))) : undefined;
  const orders = run.tradeCount === null ? "" : t("{0} 笔交易", formatNumber(run.tradeCount, 0));
  return (
    <>
      <Verdict run={run} />
      <div data-withdrawn={withdrawn}>
        <WorkbenchMetricStrip metrics={[
          excess ? { label: t("比等权对照每年多（百分点）"), value: signed(excess.point), detail: plain ? `${t("{0}。", against)}${gap}${measure ? t("这是登记的算法（{0}）；两个年化收益是复利，直接相减是 {1}。", measure, plain) : t("{0}。", registeredMeasure(plain))}` : against, lead: true }
            : { label: t("参考基准年化"), value: formatPercent(run.benchmark?.annualizedReturn), detail: benchmarkName(run) },
          { label: t("年化收益"), value: formatPercent(run.annualReturn), detail: t("总收益 {0}", formatPercent(run.totalReturn)) },
          { label: t("最大回撤"), value: drawdown(run), detail: run.calmar === null ? undefined : `Calmar ${formatNumber(run.calmar)}` },
          { label: "Sharpe", value: formatNumber(run.sharpe), detail: t("年化，未按试验次数校正") },
          { label: t("日均换手"), value: run.turnover === null ? t("未记录") : formatPercent(run.turnover), detail: orders || (withdrawn || run.turnover === null ? undefined : t("买卖合计占净值，按工作日平均（含节假日）")) },
          { label: t("总成本（元）"), value: run.totalCost === null ? t("未记录") : formatNumber(run.totalCost, 0), detail: run.slippageCost === null ? undefined : t("其中滑点 {0}", formatNumber(run.slippageCost, 0)) },
        ]} />
      </div>
      <section className="atlas-surface" aria-labelledby="backtest-nav-title">
        <header className="atlas-surface-header"><h2 id="backtest-nav-title">{t("净值与回撤{0}", withdrawn ? t("（作废）") : "")}</h2><small>{own.isError ? t("读不到对照的净值，图上只有组合。") : period(run)}</small></header>
        <div className="atlas-surface-body">
          {!run.capabilities.equity ? <StateView state="empty" title={t("没有净值序列")} detail={t("这次回测没有保存 nav.csv，不从成交倒推。")} />
            : equity.isPending ? <StateView state="loading" detail={t("正在读取净值。")} />
              : points?.length ? <EquityChart points={points} against={control ? t("等权对照") : undefined} withdrawn={withdrawn} />
                : <StateView state="error" title={t("读不到净值")} detail={equity.error?.message ?? t("净值文件是空的。")} />}
        </div>
      </section>
      <AgainstIndexes run={run} />
      <Basis run={run} />
      {run.capabilities.trades ? <BacktestOrders key={run.id} backtestId={run.id} /> : null}
    </>
  );
}

export function BacktestLabPage(): JSX.Element {
  const navigate = useNavigate();
  const query = useApi<BacktestSummary[]>(["backtests"], "/backtests", undefined, untilIndexed);
  const runs = query.data?.data;
  const lacking = unfinished(query.data?.provenance);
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
      {lacking ? <TruthNotice tone={query.data?.provenance?.refreshFailed ? "warning" : "info"}>{lacking}</TruthNotice> : null}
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
                <ResultTable label={t("回测列表")} results={listed} columns={columnsFor(runs)} name={titleOf} note={folderOf} subjectId={subject.id} onSelect={select} />
              </section>
              <Chosen>
                <WithdrawnNotice result={subject} />
                <BacktestDetail run={subject} control={controlOf(subject, runs)} />
              </Chosen>
            </>
          )}
    </div>
  );
}
