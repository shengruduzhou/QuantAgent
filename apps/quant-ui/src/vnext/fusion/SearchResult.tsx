import { useMemo, useState } from "react";
import { ArrowRight } from "@phosphor-icons/react";
import type { EChartsOption } from "echarts";
import { Link } from "react-router-dom";
import type { FusionCandidate, FusionCurves, FusionSearchDetail } from "../../api/types";
import { EChart } from "../../components/EChart";
import { StateView } from "../../components/StateView";
import { tooltipLines } from "../../components/tooltip";
import { useApi } from "../../hooks/useApi";
import { useTimeWindow } from "../../hooks/useTimeWindow";
import { chinaTime, formatNumber, formatPercent } from "../../utils/format";
import { CheckTable } from "../research/CheckTable";
import { StandingChip } from "../research/standing";
import { useVNextChartPalette } from "../theme";
import { Fact, ScrollTable } from "../workbench/parts";
import { t, tx } from "../../i18n";

const PREFERENCE: Record<string, string> = { excessReturn: t("超额"), annualReturn: t("年化"), maxDrawdown: t("回撤"), drawdownControl: t("回撤"), robustness: t("稳健") };
const count = (value: number | null): string => (value === null ? t("没有记录") : formatNumber(value, 0));

function Verdict({ search }: { search: FusionSearchDetail }): JSX.Element {
  const { trials } = search;
  const withdrawn = search.standing === "withdrawn";
  return (
    <aside className="atlas-stack">
      <section className="atlas-surface" data-rail={withdrawn ? "danger" : undefined} aria-label={t("结论")}>
        <header className="atlas-surface-header"><h2>{withdrawn ? t("当时的结论") : t("结论")}</h2><StandingChip result={search} /></header>
        <div className="atlas-surface-body">
          <p><strong>{search.headline}</strong></p>
          {withdrawn ? null : <ul className="reason-list">{search.standingReasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>}
          <dl className="atlas-facts">
            <Fact label={t("试验次数")}>{count(trials.run)}<small>{t("同类研究累计 {0} 次，DSR 按累计次数校正", count(trials.cumulative))}</small></Fact>
            <Fact label={t("评估区间")}>{search.evaluation ? t("{0} 至 {1}", search.evaluation.start, search.evaluation.end) : t("没有记录")}</Fact>
            <Fact label={t("持有周期")}>{tx("{0} 个交易日{1}", count(search.horizonDays), <small>{t("每期持仓 {0} 只，每次换仓成本 {1} bps", count(search.topK), count(search.transactionCostBps))}</small>)}</Fact>
            <Fact label={t("首选标准")}>{Object.entries(search.preference).map(([key, weight]) => `${PREFERENCE[key] ?? key} ${formatPercent(weight, 0)}`).join(t("，")) || t("没有记录")}<small>{t("只在前沿方案里排序，不影响谁进入前沿")}</small></Fact>
            <Fact label={t("生成时间")}>{chinaTime(search.generatedAt) ?? t("未知")}</Fact>
          </dl>
          <Link className="ops-link" to={`/council?run=${search.id}`}>{tx("查看议事会审查 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>
          <Link className="ops-link" to={`/runtime?query=${encodeURIComponent(search.path)}`}>{tx("打开产物文件 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>
        </div>
      </section>
      <section className="atlas-surface" aria-label={t("读数时注意")}>
        <header className="atlas-surface-header"><h2>{t("读数时注意")}</h2></header>
        <div className="atlas-surface-body"><ul className="reason-list">{search.caveats.map((note) => <li key={note}>{note}</li>)}</ul></div>
      </section>
    </aside>
  );
}

/** Risk against reward. Colour says who is on the frontier, shape says who is a control. */
function Frontier({ candidates, selected, withdrawn, onSelect }: {
  candidates: FusionCandidate[];
  selected: string;
  withdrawn: boolean;
  onSelect: (id: string) => void;
}): JSX.Element {
  const palette = useVNextChartPalette();
  const option = useMemo<EChartsOption>(() => {
    const group = (name: string, onFrontier: boolean, isControl: boolean) => {
      const color = onFrontier && !withdrawn ? palette.primary : palette.muted;
      return {
        name, type: "scatter" as const, symbol: isControl ? "diamond" : "circle", symbolSize: isControl ? 12 : 10,
        itemStyle: { color: onFrontier ? color : "transparent", borderColor: color, borderWidth: 2 },
        data: candidates.filter((item) => item.onFrontier === onFrontier && item.isControl === isControl).map((item) => ({
          id: item.id, name: item.label, value: [item.metrics.maxDrawdown, item.metrics.excessReturn],
          ...(item.id === selected ? { symbolSize: 18, label: { show: true, formatter: "{b}", position: "right" as const, color: palette.text, fontSize: 12 } } : {}),
        })),
      };
    };
    const series = [group(t("前沿"), true, false), group(t("前沿对照"), true, true), group(t("其他方案"), false, false), group(t("其他对照"), false, true)].filter(({ data }) => data.length);
    const axis = { type: "value" as const, scale: true, nameLocation: "middle" as const, axisLabel: { fontSize: 11, formatter: (value: number) => `${Math.round(value * 1000) / 10}%` } };
    return {
      animation: false,
      legend: { itemWidth: 12, itemHeight: 12, itemGap: 12 },
      grid: { left: 64, right: 24, top: 36, bottom: 48 },
      tooltip: {
        trigger: "item", textStyle: { fontSize: 12 },
        formatter: (point) => {
          const { name, value } = point as unknown as { name: string; value: [number, number] };
          return tooltipLines(name, [t("年化超额 {0}", formatPercent(value[1])), t("最大回撤 {0}", formatPercent(value[0]))]);
        },
      },
      xAxis: { ...axis, name: t("最大回撤"), nameGap: 28 },
      yAxis: { ...axis, name: t("年化超额"), nameGap: 46 },
      series,
    };
  }, [candidates, palette, selected, withdrawn]);
  return (
    <EChart
      option={option} style={{ height: 300 }} ariaLabel={t("{0} 个方案的年化超额与最大回撤；数值见下表", candidates.length)}
      onClick={(point) => { const id = (point as { data?: { id?: string } }).data?.id; if (id) onSelect(id); }}
    />
  );
}

function CandidateTable({ candidates, chosen, selected, onSelect }: {
  candidates: FusionCandidate[];
  chosen: string | undefined;
  selected: string;
  onSelect: (id: string) => void;
}): JSX.Element {
  return (
    <ScrollTable label={t("方案")}>
      <thead><tr><th scope="col">{t("方案")}</th><th scope="col" className="num">{t("年化超额")}</th><th scope="col" className="num">{t("年化")}</th><th scope="col" className="num">{t("最大回撤")}</th><th scope="col" className="num">Sharpe</th><th scope="col" className="num">{t("每次换手")}</th><th scope="col" className="num">{t("稳健评分")}</th></tr></thead>
      <tbody>
        {candidates.map(({ id, label, isControl, onFrontier, metrics }) => (
          <tr key={id} aria-selected={id === selected} onClick={() => onSelect(id)}>
            <th scope="row">
              <span className="atlas-row">
                <button type="button" aria-pressed={id === selected} onClick={() => onSelect(id)}>{label}</button>
                {id === chosen ? <span className="atlas-chip" data-tone="primary">{t("首选")}</span> : null}
                {onFrontier ? <span className="atlas-chip">{t("前沿")}</span> : null}
                {isControl ? <span className="atlas-chip">{t("对照")}</span> : null}
              </span>
            </th>
            {metrics.observations ? (
              <>
                <td className="num">{formatPercent(metrics.excessReturn)}</td>
                <td className="num">{formatPercent(metrics.annualReturn)}</td>
                <td className="num">{formatPercent(metrics.maxDrawdown)}</td>
                <td className="num">{formatNumber(metrics.sharpe)}</td>
                <td className="num">{formatPercent(metrics.averageTurnover, 0)}</td>
                <td className="num">{formatNumber(metrics.robustness)}</td>
              </>
            ) : <td colSpan={6}>{t("没有样本外结果")}</td>}
          </tr>
        ))}
      </tbody>
    </ScrollTable>
  );
}

interface Line { id: string; name: string; color: string }
const NO_DATES: string[] = [];

function Curves({ searchId, lines }: { searchId: string; lines: Line[] }): JSX.Element {
  const query = useApi<FusionCurves>(["fusion-nav", searchId], `/fusion/runs/${searchId}/nav`, { candidates: lines.map(({ id }) => id).join(",") });
  const curves = query.data?.data;
  const { time } = useTimeWindow(curves?.dates ?? NO_DATES);
  const option = useMemo<EChartsOption | null>(() => (curves?.dates.length ? {
    animation: false,
    legend: { show: true },
    tooltip: { trigger: "axis", textStyle: { fontSize: 12 }, valueFormatter: (value) => (typeof value === "number" ? value.toFixed(3) : t("没有数据")) },
    grid: { left: 48, right: 40, top: 48, bottom: 56 }, // two legend rows on a phone
    xAxis: { type: "category", boundaryGap: false, data: curves.dates, axisTick: { show: false }, axisLabel: { fontSize: 11 } },
    yAxis: { type: "value", scale: true, axisTick: { show: false }, axisLine: { show: false }, axisLabel: { fontSize: 11 } },
    series: lines.filter(({ id }) => curves.series[id]).map(({ id, name, color }) => ({
      name, type: "line" as const, data: curves.series[id], showSymbol: false, connectNulls: false,
      lineStyle: { color, width: 2 }, itemStyle: { color },
    })),
  } : null), [curves, lines]);
  if (query.error) return <StateView state="error" title={t("读不到净值")} detail={query.error.message} />;
  if (!curves) return <StateView state="loading" detail={t("正在读取净值。")} />;
  if (!option) return <StateView state="empty" title={t("没有净值")} detail={t("这次搜索没有写出净值文件。")} />;
  return <EChart option={option} time={time} style={{ height: 300 }} ariaLabel={t("样本外净值：{0}", lines.map(({ name }) => name).join(t("、")))} />;
}

function CandidateDetail({ candidate, search }: { candidate: FusionCandidate; search: FusionSearchDetail }): JSX.Element {
  const factors = [...search.factors].sort((a, b) => Math.abs(candidate.weights[b.name] ?? 0) - Math.abs(candidate.weights[a.name] ?? 0));
  const parts = candidate.robustnessBreakdown;
  const folds = <>{candidate.folds.map((fold) => <th scope="col" className="num" key={fold.foldIndex}>{t("第 {0} 折", fold.foldIndex + 1)}</th>)}</>;
  return (
    <section className="atlas-surface" aria-label={t("方案详情")} data-withdrawn={search.standing === "withdrawn"}>
      <header className="atlas-surface-header"><h2>{candidate.label}</h2><small>{candidate.isControl ? t("对照方案，不读训练段") : t("每一折只用训练段重新拟合")}</small></header>
      <ScrollTable label={t("每一折的结果")}>
        <thead><tr><th scope="col">{t("折")}</th>{folds}</tr></thead>
        <tbody>
          <tr><th scope="row">{t("测试段")}</th>{candidate.folds.map((fold) => <td className="num when" data-fact key={fold.foldIndex}>{fold.testStart}<br />{fold.testEnd}</td>)}</tr>
          <tr><th scope="row">{t("年化超额")}</th>{candidate.folds.map((fold) => <td className="num" key={fold.foldIndex}>{formatPercent(fold.metrics.excessReturn)}</td>)}</tr>
          <tr><th scope="row">{t("最大回撤")}</th>{candidate.folds.map((fold) => <td className="num" key={fold.foldIndex}>{formatPercent(fold.metrics.maxDrawdown)}</td>)}</tr>
        </tbody>
      </ScrollTable>
      <details>
        <summary>{t("{0} 个因子的权重", factors.length)}</summary>
        <ScrollTable label={t("每一折的权重")}>
          <thead><tr><th scope="col">{t("因子")}</th><th scope="col" className="num">{t("中位数")}</th>{folds}</tr></thead>
          <tbody>
            {factors.map(({ name, label }) => (
              <tr key={name}>
                <th scope="row">{label}</th>
                <td className="num">{formatPercent(candidate.weights[name], 1)}</td>
                {candidate.folds.map((fold) => <td className="num" key={fold.foldIndex}>{formatPercent(fold.weights[name], 1)}</td>)}
              </tr>
            ))}
          </tbody>
        </ScrollTable>
      </details>
      <details>
        <summary>{t("稳健评分 {0} 怎么来的", formatNumber(candidate.metrics.robustness))}</summary>
        <div className="atlas-surface-body">
          <p className="atlas-note">{t("由下面四项加权得出。每项都在 0 到 1 之间，没有合格线。")}</p>
          <dl className="atlas-facts" data-columns="2" data-labels="wide">
            <Fact label={t("折间一致性")}>{formatNumber(parts.foldConsistency)}<small>{t("超额为正的折越多、波动越小，分数越高")}</small></Fact>
            <Fact label={t("不过拟合的概率")}>{formatNumber(parts.overfittingResistance)}<small>{t("1 减 PBO，全部方案共用一个值")}</small></Fact>
            <Fact label="DSR">{formatNumber(parts.deflatedSharpeProbability)}<small>{t("按累计试验次数校正后的 Sharpe 概率")}</small></Fact>
            <Fact label={t("最差一折")}>{formatNumber(parts.regimeConsistency)}<small>{t("最低的 Sharpe 换算到 0 到 1，0.5 表示 Sharpe 为 0")}</small></Fact>
          </dl>
        </div>
      </details>
    </section>
  );
}

export function SearchResult({ search }: { search: FusionSearchDetail }): JSX.Element {
  const palette = useVNextChartPalette();
  const [picked, setPicked] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  const { candidates } = search;
  const withdrawn = search.standing === "withdrawn";
  const candidate = candidates.find(({ id }) => id === picked) ?? candidates.find(({ id }) => id === search.preferred?.id) ?? candidates[0];
  const measured = candidates.filter(({ metrics }) => metrics.observations);
  const equal = measured.find(({ scheme }) => scheme === "equal");
  const single = measured.filter(({ scheme }) => scheme === "single_factor").reduce<FusionCandidate | undefined>((best, item) => (best && best.metrics.excessReturn >= item.metrics.excessReturn ? best : item), undefined);
  // The chosen scheme against the two simplest alternatives; each role keeps its colour.
  const lines = useMemo(() => {
    const roles = [
      { item: candidate, name: candidate?.label ?? "", color: palette.primary },
      { item: equal, name: equal?.label ?? "", color: palette.series[1] },
      { item: single, name: t("最好的{0}", single?.label ?? ""), color: palette.series[2] },
    ];
    return roles.flatMap(({ item, name, color }, index) => (item && roles.findIndex((role) => role.item?.id === item.id) === index ? [{ id: item.id, name, color: withdrawn ? palette.muted : color }] : []));
  }, [candidate, equal, palette, single, withdrawn]);

  if (!candidate) return <StateView state="empty" title={t("没有候选方案")} detail={t("这次搜索没有写出方案。请看任务日志。")} />;
  const shortlist = candidates.filter((item) => item.onFrontier || [candidate.id, equal?.id, single?.id].includes(item.id));
  return (
    <div className="atlas-split">
      <Verdict search={search} />
      <div className="atlas-stack">
        {search.acceptance ? <CheckTable title={t("研究检查")} acceptance={search.acceptance} /> : null}
        <section className="atlas-surface" aria-label={t("方案对比")} data-withdrawn={withdrawn}>
          <header className="atlas-surface-header"><h2>{t("方案对比{0}", withdrawn ? t("（作废）") : "")}</h2><small>{t("前沿：没有别的方案在超额、年化、回撤和稳健上都不比它差")}</small></header>
          <div className="atlas-surface-body"><Frontier candidates={measured} selected={candidate.id} withdrawn={withdrawn} onSelect={setPicked} /></div>
          <CandidateTable candidates={all ? candidates : shortlist} chosen={search.preferred?.id} selected={candidate.id} onSelect={setPicked} />
          {shortlist.length < candidates.length ? <div className="atlas-surface-body"><div className="atlas-row"><button type="button" className="atlas-action" aria-pressed={all} onClick={() => setAll(!all)}>{all ? t("只看前沿和主要对照") : t("显示全部 {0} 个方案", candidates.length)}</button></div></div> : null}
        </section>
        <section className="atlas-surface" aria-label={t("样本外净值")}>
          <header className="atlas-surface-header"><h2>{t("样本外净值{0}", withdrawn ? t("（作废）") : "")}</h2><small>{t("已扣成本，起点为 1")}</small></header>
          <div className="atlas-surface-body"><Curves searchId={search.id} lines={lines} /></div>
        </section>
        <CandidateDetail candidate={candidate} search={search} />
      </div>
    </div>
  );
}
