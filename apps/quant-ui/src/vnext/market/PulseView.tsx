import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../../components/EChart";
import { useApi } from "../../hooks/useApi";
import { useVNextChartPalette } from "../theme";
import { WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { DataTable, MarketPanel, SourceState, countOf, money, timeFromMs } from "./marketUi";

interface HotItem { thscode?: string; name?: string; rank?: number; rank_change?: number | null }
interface DragonItem { thscode?: string; name?: string; range_days?: number; net_value?: number; org_net_value?: number; hot_money_net_value?: number }
interface LimitUpItem { thscode?: string; name?: string; limit_up_time?: string; limit_up_reason?: string | null; continue_day_text?: string; continue_day_cnt?: number; seal_money?: number }
interface AnomalyItem { stock_name?: string; analysis_content?: string; thscode?: string; tag_name?: string }
interface LadderRow { date?: string; boards?: Record<string, Array<{ board_num?: number }>> }
interface Panel<T> { timestamp?: number; item?: T[]; stock_items?: DragonItem[]; stock_count?: number; trade_date?: string; pagination?: { total?: number } }

interface Intelligence {
  panels: {
    hotDay?: Panel<HotItem> | null;
    skyrocketDay?: Panel<HotItem> | null;
    dragonAll?: Panel<never> | null;
    limitPool?: Panel<LimitUpItem> | null;
    limitLadder?: Panel<LadderRow> | null;
    anomalyList?: Panel<AnomalyItem> | null;
  };
}

function RankedList({ title, items }: { title: string; items?: HotItem[] }): JSX.Element {
  return (
    <div>
      <h3>{title}</h3>
      {items?.length ? <ol className="market-ranked">{items.slice(0, 10).map((item) => (
        <li key={item.thscode ?? item.name}><b>{item.rank ?? "—"}</b><span>{item.name ?? item.thscode}</span><small>{item.rank_change == null ? "—" : `${item.rank_change > 0 ? "+" : ""}${item.rank_change} 位`}</small></li>
      ))}</ol> : <p>没有取到这张榜单。</p>}
    </div>
  );
}

export function PulseView(): JSX.Element {
  const palette = useVNextChartPalette();
  const query = useApi<Intelligence>(["market-intelligence"], "/market/intelligence", undefined, { staleTime: 30_000 });
  const panels = query.data?.data?.panels;
  const dragon = useMemo(() => [...(panels?.dragonAll?.stock_items ?? [])].sort((a, b) => Math.abs(b.net_value ?? 0) - Math.abs(a.net_value ?? 0)).slice(0, 10), [panels]);
  // The ladder starts at two boards: a day without one has no height, not zero.
  const ladder = useMemo(() => [...(panels?.limitLadder?.item ?? [])]
    .sort((a, b) => String(a.date).localeCompare(String(b.date)))
    .map((row) => {
      const heights = Object.values(row.boards ?? {}).flat().flatMap((stock) => stock.board_num ?? []);
      return { date: row.date ?? "—", height: heights.length ? Math.max(...heights) : null };
    }), [panels]);
  const lastRung = ladder.at(-1);

  const ladderOption = useMemo<EChartsOption>(() => ({
    animation: false,
    tooltip: { trigger: "axis" },
    grid: { left: 40, right: 16, top: 16, bottom: 32 },
    xAxis: { type: "category", data: ladder.map((row) => row.date), axisLabel: { hideOverlap: true } },
    yAxis: { type: "value", minInterval: 1 },
    series: [{ name: "最高连板", type: "line", data: ladder.map((row) => row.height), symbolSize: 8, lineStyle: { color: palette.primary, width: 2 }, itemStyle: { color: palette.primary } }],
  }), [ladder, palette.primary]);

  if (!panels) return <SourceState query={query} empty="市场情报接口没有返回内容。" />;
  const limitUps = panels.limitPool?.item;
  const issues = query.data?.issues ?? [];
  return (
    <>
      <WorkbenchMetricStrip metrics={[
        { label: "涨停家数", value: panels.limitPool ? String(panels.limitPool.pagination?.total ?? limitUps?.length ?? "—") : "—", detail: panels.limitPool ? timeFromMs(panels.limitPool.timestamp) : "没有取到涨停池" },
        { label: "最高连板", value: lastRung ? (lastRung.height === null ? "无连板" : String(lastRung.height)) : "—", detail: lastRung?.date ?? "没有取到天梯" },
        { label: "龙虎榜", value: panels.dragonAll ? String(panels.dragonAll.stock_count ?? panels.dragonAll.stock_items?.length ?? "—") : "—", detail: panels.dragonAll?.trade_date ?? "没有取到龙虎榜" },
        { label: "当日异动", value: countOf(panels.anomalyList?.item), detail: panels.anomalyList ? timeFromMs(panels.anomalyList.timestamp) : "没有取到异动" },
      ]} />
      {issues.length ? <p className="market-note" role="note">部分数据没有取到：{issues.map((issue) => issue.message).join("；")}</p> : null}
      <div className="market-columns">
        <MarketPanel title="涨停池" note="按连板数排序，封单额单位元">
          {limitUps?.length ? <DataTable label="涨停池" headers={["股票", "连板", "涨停时间", "封单额", "原因"]} numeric={[3]} rows={limitUps.slice(0, 15).map((item) => [item.name ?? item.thscode ?? "—", item.continue_day_text ?? String(item.continue_day_cnt ?? "—"), item.limit_up_time ?? "—", money(item.seal_money), item.limit_up_reason ?? "—"])} /> : <p>没有取到涨停池。</p>}
        </MarketPanel>
        <MarketPanel title="近 30 日最高连板">
          {ladder.length ? <EChart option={ladderOption} className="market-chart" ariaLabel="近 30 个交易日每日最高连板数" /> : <p>没有取到连板天梯。</p>}
        </MarketPanel>
        <MarketPanel title="龙虎榜净买入" note={panels.dragonAll?.trade_date ? `${panels.dragonAll.trade_date}，单位元` : undefined}>
          {dragon.length ? <DataTable label="龙虎榜净买入" headers={["股票", "上榜口径", "净买入", "机构", "游资"]} numeric={[2, 3, 4]} rows={dragon.map((item) => [item.name ?? item.thscode ?? "—", item.range_days ? `${item.range_days} 日` : "—", money(item.net_value), money(item.org_net_value), money(item.hot_money_net_value)])} /> : <p>没有取到龙虎榜。</p>}
        </MarketPanel>
        <MarketPanel title="人气榜" note={`${timeFromMs(panels.hotDay?.timestamp ?? panels.skyrocketDay?.timestamp)}，变化的是名次`}>
          <div className="market-ranked-columns"><RankedList title="24 小时热股" items={panels.hotDay?.item} /><RankedList title="当日飙升" items={panels.skyrocketDay?.item} /></div>
        </MarketPanel>
        <MarketPanel title="当日异动原因">
          {panels.anomalyList?.item?.length ? <DataTable label="当日异动原因" headers={["标签", "股票", "解读"]} rows={panels.anomalyList.item.slice(0, 15).map((item) => [item.tag_name ?? "—", item.stock_name ?? item.thscode ?? "—", item.analysis_content ?? "—"])} /> : <p>没有取到异动解读。</p>}
        </MarketPanel>
      </div>
    </>
  );
}
