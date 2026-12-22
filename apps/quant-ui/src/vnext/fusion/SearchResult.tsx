import { useMemo, useState } from "react";
import { ArrowRight } from "@phosphor-icons/react";
import type { EChartsOption } from "echarts";
import { Link } from "react-router-dom";
import type { FusionCandidate, FusionCurves, FusionSearchDetail } from "../../api/types";
import { EChart } from "../../components/EChart";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatNumber, formatPercent } from "../../utils/format";
import { CheckTable } from "../research/CheckTable";
import { StandingChip } from "../research/standing";
import { useVNextChartPalette } from "../theme";
import { Fact, ScrollTable } from "../workbench/parts";

const PREFERENCE: Record<string, string> = { excessReturn: "超额", annualReturn: "年化", maxDrawdown: "回撤", drawdownControl: "回撤", robustness: "稳健" };
const count = (value: number | null): string => (value === null ? "没有记录" : formatNumber(value, 0));

function Verdict({ search }: { search: FusionSearchDetail }): JSX.Element {
  const { trials } = search;
  const withdrawn = search.standing === "withdrawn";
  return (
    <aside className="atlas-stack">
      <section className="atlas-surface" data-rail={withdrawn ? "danger" : undefined} aria-label="结论">
        <header className="atlas-surface-header"><h3>{withdrawn ? "当时的结论" : "结论"}</h3><StandingChip result={search} /></header>
        <div className="atlas-surface-body">
          <p><strong>{search.headline}</strong></p>
          {withdrawn ? null : <ul className="reason-list">{search.standingReasons.map((reason) => <li key={reason}>{reason}</li>)}</ul>}
          <dl className="atlas-facts">
            <Fact label="试验次数">{count(trials.run)}<small>同类研究累计 {count(trials.cumulative)} 次，DSR 按累计次数校正</small></Fact>
            <Fact label="评估区间">{search.evaluation ? `${search.evaluation.start} 至 ${search.evaluation.end}` : "没有记录"}</Fact>
            <Fact label="持有周期">{count(search.horizonDays)} 个交易日<small>每期持仓 {count(search.topK)} 只，每次换仓成本 {count(search.transactionCostBps)} bps</small></Fact>
            <Fact label="首选标准">{Object.entries(search.preference).map(([key, weight]) => `${PREFERENCE[key] ?? key} ${formatPercent(weight, 0)}`).join("，") || "没有记录"}<small>只在前沿方案里排序，不影响谁进入前沿</small></Fact>
            <Fact label="生成时间">{chinaTime(search.generatedAt) ?? "未知"}</Fact>
          </dl>
          <Link className="ops-link" to={`/council?run=${search.id}`}>查看议事会审查 <ArrowRight size={12} aria-hidden="true" /></Link>
          <Link className="ops-link" to={`/runtime?query=${encodeURIComponent(search.path)}`}>打开产物文件 <ArrowRight size={12} aria-hidden="true" /></Link>
        </div>
      </section>
      <section className="atlas-surface" aria-label="读数时注意">
        <header className="atlas-surface-header"><h3>读数时注意</h3></header>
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
    const series = [group("前沿", true, false), group("前沿对照", true, true), group("其他方案", false, false), group("其他对照", false, true)].filter(({ data }) => data.length);
    const axis = { type: "value" as const, scale: true, nameLocation: "middle" as const, axisLabel: { fontSize: 11, formatter: (value: number) => `${Math.round(value * 1000) / 10}%` } };
    return {
      animation: false,
      legend: { top: 0, left: 0, itemWidth: 12, itemHeight: 12, itemGap: 12, textStyle: { fontSize: 12 } },
      grid: { left: 64, right: 24, top: 36, bottom: 48 },
      tooltip: {
        trigger: "item", textStyle: { fontSize: 12 },
        formatter: (point) => {
          const { name, value } = point as unknown as { name: string; value: [number, number] };
          return `${name}<br/>年化超额 ${formatPercent(value[1])}<br/>最大回撤 ${formatPercent(value[0])}`;
        },
      },
      xAxis: { ...axis, name: "最大回撤", nameGap: 28 },
      yAxis: { ...axis, name: "年化超额", nameGap: 46 },
      series,
    };
  }, [candidates, palette, selected, withdrawn]);
  return (
    <EChart
      option={option} className="chart" style={{ height: 300 }} ariaLabel={`${candidates.length} 个方案的年化超额与最大回撤；数值见下表`}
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
    <ScrollTable label="方案">
      <thead><tr><th scope="col">方案</th><th scope="col" className="num">年化超额</th><th scope="col" className="num">年化</th><th scope="col" className="num">最大回撤</th><th scope="col" className="num">Sharpe</th><th scope="col" className="num">每次换手</th><th scope="col" className="num">稳健评分</th></tr></thead>
      <tbody>
        {candidates.map(({ id, label, isControl, onFrontier, metrics }) => (
          <tr key={id} aria-selected={id === selected} onClick={() => onSelect(id)}>
            <th scope="row">
              <span className="atlas-row">
                <button type="button" aria-pressed={id === selected} onClick={() => onSelect(id)}>{label}</button>
                {id === chosen ? <span className="atlas-chip" data-tone="primary">首选</span> : null}
                {onFrontier ? <span className="atlas-chip">前沿</span> : null}
                {isControl ? <span className="atlas-chip">对照</span> : null}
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
            ) : <td colSpan={6}>没有样本外结果</td>}
          </tr>
        ))}
      </tbody>
    </ScrollTable>
  );
}

interface Line { id: string; name: string; color: string }

function Curves({ searchId, lines }: { searchId: string; lines: Line[] }): JSX.Element {
  const query = useApi<FusionCurves>(["fusion-nav", searchId], `/fusion/runs/${searchId}/nav`, { candidates: lines.map(({ id }) => id).join(",") });
  const curves = query.data?.data;
  const option = useMemo<EChartsOption | null>(() => (curves?.dates.length ? {
    animation: false,
    legend: { top: 0, left: 0, itemWidth: 16, itemHeight: 2, textStyle: { fontSize: 12 } },
    tooltip: { trigger: "axis", textStyle: { fontSize: 12 }, valueFormatter: (value) => (typeof value === "number" ? value.toFixed(3) : "没有数据") },
    grid: { left: 48, right: 16, top: 48, bottom: 56 }, // two legend rows on a phone
    xAxis: { type: "category", boundaryGap: false, data: curves.dates, axisTick: { show: false }, axisLabel: { fontSize: 11, hideOverlap: true } },
    yAxis: { type: "value", scale: true, axisTick: { show: false }, axisLine: { show: false }, axisLabel: { fontSize: 11 } },
    dataZoom: [
      { type: "inside", filterMode: "none", zoomOnMouseWheel: true, moveOnMouseMove: true, moveOnMouseWheel: false },
      { type: "slider", bottom: 2, height: 16, showDetail: false },
    ],
    series: lines.filter(({ id }) => curves.series[id]).map(({ id, name, color }) => ({
      name, type: "line" as const, data: curves.series[id], showSymbol: false, connectNulls: false,
      lineStyle: { color, width: 2 }, itemStyle: { color },
    })),
  } : null), [curves, lines]);
  if (query.error) return <StateView state="error" title="读不到净值" detail={query.error.message} />;
  if (!curves) return <StateView state="loading" detail="正在读取净值。" />;
  if (!option) return <StateView state="empty" title="没有净值" detail="这次搜索没有写出净值文件。" />;
  return <EChart option={option} className="chart" style={{ height: 300 }} ariaLabel={`样本外净值：${lines.map(({ name }) => name).join("、")}；滚轮缩放，拖动平移`} />;
}

function CandidateDetail({ candidate, search }: { candidate: FusionCandidate; search: FusionSearchDetail }): JSX.Element {
  const factors = [...search.factors].sort((a, b) => Math.abs(candidate.weights[b.name] ?? 0) - Math.abs(candidate.weights[a.name] ?? 0));
  const parts = candidate.robustnessBreakdown;
  const folds = <>{candidate.folds.map((fold) => <th scope="col" className="num" key={fold.foldIndex}>第 {fold.foldIndex + 1} 折</th>)}</>;
  return (
    <section className="atlas-surface" aria-label="方案详情" data-withdrawn={search.standing === "withdrawn"}>
      <header className="atlas-surface-header"><h3>{candidate.label}</h3><small>{candidate.isControl ? "对照方案，不读训练段" : "每一折只用训练段重新拟合"}</small></header>
      <ScrollTable label="每一折的结果">
        <thead><tr><th scope="col">折</th>{folds}</tr></thead>
        <tbody>
          <tr><th scope="row">测试段</th>{candidate.folds.map((fold) => <td className="num when" data-fact key={fold.foldIndex}>{fold.testStart}<br />{fold.testEnd}</td>)}</tr>
          <tr><th scope="row">年化超额</th>{candidate.folds.map((fold) => <td className="num" key={fold.foldIndex}>{formatPercent(fold.metrics.excessReturn)}</td>)}</tr>
          <tr><th scope="row">最大回撤</th>{candidate.folds.map((fold) => <td className="num" key={fold.foldIndex}>{formatPercent(fold.metrics.maxDrawdown)}</td>)}</tr>
        </tbody>
      </ScrollTable>
      <details>
        <summary>{factors.length} 个因子的权重</summary>
        <ScrollTable label="每一折的权重">
          <thead><tr><th scope="col">因子</th><th scope="col" className="num">中位数</th>{folds}</tr></thead>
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
        <summary>稳健评分 {formatNumber(candidate.metrics.robustness)} 怎么来的</summary>
        <div className="atlas-surface-body">
          <p className="atlas-note">由下面四项加权得出。每项都在 0 到 1 之间，没有合格线。</p>
          <dl className="atlas-facts" data-columns="2" data-labels="wide">
            <Fact label="折间一致性">{formatNumber(parts.foldConsistency)}<small>超额为正的折越多、波动越小，分数越高</small></Fact>
            <Fact label="不过拟合的概率">{formatNumber(parts.overfittingResistance)}<small>1 减 PBO，全部方案共用一个值</small></Fact>
            <Fact label="DSR">{formatNumber(parts.deflatedSharpeProbability)}<small>按累计试验次数校正后的 Sharpe 概率</small></Fact>
            <Fact label="最差一折">{formatNumber(parts.regimeConsistency)}<small>最低的 Sharpe 换算到 0 到 1，0.5 表示 Sharpe 为 0</small></Fact>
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
      { item: single, name: `最好的${single?.label ?? ""}`, color: palette.series[2] },
    ];
    return roles.flatMap(({ item, name, color }, index) => (item && roles.findIndex((role) => role.item?.id === item.id) === index ? [{ id: item.id, name, color: withdrawn ? palette.muted : color }] : []));
  }, [candidate, equal, palette, single, withdrawn]);

  if (!candidate) return <StateView state="empty" title="没有候选方案" detail="这次搜索没有写出方案。请看任务日志。" />;
  const shortlist = candidates.filter((item) => item.onFrontier || [candidate.id, equal?.id, single?.id].includes(item.id));
  return (
    <div className="atlas-split">
      <Verdict search={search} />
      <div className="atlas-stack">
        {search.acceptance ? <CheckTable title="研究检查" acceptance={search.acceptance} /> : null}
        <section className="atlas-surface" aria-label="方案对比" data-withdrawn={withdrawn}>
          <header className="atlas-surface-header"><h3>方案对比{withdrawn ? "（作废）" : ""}</h3><small>前沿：没有别的方案在超额、年化、回撤和稳健上都不比它差</small></header>
          <div className="atlas-surface-body"><Frontier candidates={measured} selected={candidate.id} withdrawn={withdrawn} onSelect={setPicked} /></div>
          <CandidateTable candidates={all ? candidates : shortlist} chosen={search.preferred?.id} selected={candidate.id} onSelect={setPicked} />
          {shortlist.length < candidates.length ? <div className="atlas-surface-body"><div className="atlas-row"><button type="button" className="atlas-action" aria-pressed={all} onClick={() => setAll(!all)}>{all ? "只看前沿和主要对照" : `显示全部 ${candidates.length} 个方案`}</button></div></div> : null}
        </section>
        <section className="atlas-surface" aria-label="样本外净值">
          <header className="atlas-surface-header"><h3>样本外净值{withdrawn ? "（作废）" : ""}</h3><small>已扣成本，起点为 1</small></header>
          <div className="atlas-surface-body"><Curves searchId={search.id} lines={lines} /></div>
        </section>
        <CandidateDetail candidate={candidate} search={search} />
      </div>
    </div>
  );
}
