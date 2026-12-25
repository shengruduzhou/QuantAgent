import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../../components/EChart";
import { useApi } from "../../hooks/useApi";
import { useVNextChartPalette } from "../theme";
import { WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { DataTable } from "../workbench/DataTable";
import { MarketPanel, SourceState, countOf, money, timeFromMs } from "./marketUi";
import { t } from "../../i18n";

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
        <li key={item.thscode ?? item.name}><b>{item.rank ?? "—"}</b><span>{item.name ?? item.thscode}</span><small>{item.rank_change == null ? "—" : t("{0}{1} 位", item.rank_change > 0 ? "+" : "", item.rank_change)}</small></li>
      ))}</ol> : <p>{t("没有取到这张榜单。")}</p>}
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
    grid: { left: 40, right: 40, top: 16, bottom: 32 },
    xAxis: { type: "category", data: ladder.map((row) => row.date) },
    yAxis: { type: "value", minInterval: 1 },
    series: [{ name: t("最高连板"), type: "line", data: ladder.map((row) => row.height), symbolSize: 8, lineStyle: { color: palette.primary, width: 2 }, itemStyle: { color: palette.primary } }],
  }), [ladder, palette.primary]);

  if (!panels) return <SourceState query={query} empty={t("市场情报接口没有返回内容。")} />;
  const limitUps = panels.limitPool?.item;
  const issues = query.data?.issues ?? [];
  return (
    <>
      <WorkbenchMetricStrip metrics={[
        { label: t("涨停家数"), value: panels.limitPool ? String(panels.limitPool.pagination?.total ?? limitUps?.length ?? "—") : "—", detail: panels.limitPool ? timeFromMs(panels.limitPool.timestamp) : t("没有取到涨停池") },
        { label: t("最高连板"), value: lastRung ? (lastRung.height === null ? t("无连板") : String(lastRung.height)) : "—", detail: lastRung?.date ?? t("没有取到天梯") },
        { label: t("龙虎榜"), value: panels.dragonAll ? String(panels.dragonAll.stock_count ?? panels.dragonAll.stock_items?.length ?? "—") : "—", detail: panels.dragonAll?.trade_date ?? t("没有取到龙虎榜") },
        { label: t("当日异动"), value: countOf(panels.anomalyList?.item), detail: panels.anomalyList ? timeFromMs(panels.anomalyList.timestamp) : t("没有取到异动") },
      ]} />
      {issues.length ? <p className="market-note" role="note">{t("部分数据没有取到：{0}", issues.map((issue) => issue.message).join(t("；")))}</p> : null}
      <div className="market-columns">
        <MarketPanel title={t("涨停池")} note={t("按连板数排序，封单额单位元")}>
          {limitUps?.length ? <DataTable
            label={t("涨停池")} rows={limitUps.slice(0, 15)} rowKey={(_, index) => String(index)} height="list"
            columns={[
              { header: t("股票"), cell: ({ name, thscode }) => name ?? thscode ?? "—" },
              { header: t("连板"), short: true, cell: ({ continue_day_text: text, continue_day_cnt: days }) => text ?? String(days ?? "—") },
              { header: t("涨停时间"), short: true, cell: ({ limit_up_time: time }) => time ?? "—" },
              { header: t("封单额"), numeric: true, cell: ({ seal_money: value }) => money(value) },
              { header: t("原因"), cell: ({ limit_up_reason: reason }) => reason ?? "—" },
            ]}
          /> : <p>{t("没有取到涨停池。")}</p>}
        </MarketPanel>
        <MarketPanel title={t("近 30 日最高连板")}>
          {ladder.length ? <EChart option={ladderOption} className="market-chart" ariaLabel={t("近 30 个交易日每日最高连板数")} /> : <p>{t("没有取到连板天梯。")}</p>}
        </MarketPanel>
        <MarketPanel title={t("龙虎榜净买入")} note={panels.dragonAll?.trade_date ? t("{0}，单位元", panels.dragonAll.trade_date) : undefined}>
          {dragon.length ? <DataTable
            label={t("龙虎榜净买入")} rows={dragon} rowKey={(_, index) => String(index)} height="list"
            columns={[
              { header: t("股票"), cell: ({ name, thscode }) => name ?? thscode ?? "—" },
              { header: t("上榜口径"), short: true, cell: ({ range_days: days }) => (days ? t("{0} 日", days) : "—") },
              { header: t("净买入"), numeric: true, cell: ({ net_value: value }) => money(value) },
              { header: t("机构"), numeric: true, cell: ({ org_net_value: value }) => money(value) },
              { header: t("游资"), numeric: true, cell: ({ hot_money_net_value: value }) => money(value) },
            ]}
          /> : <p>{t("没有取到龙虎榜。")}</p>}
        </MarketPanel>
        <MarketPanel title={t("人气榜")} note={t("{0}，变化的是名次", timeFromMs(panels.hotDay?.timestamp ?? panels.skyrocketDay?.timestamp))}>
          <div className="market-ranked-columns"><RankedList title={t("24 小时热股")} items={panels.hotDay?.item} /><RankedList title={t("当日飙升")} items={panels.skyrocketDay?.item} /></div>
        </MarketPanel>
        <MarketPanel title={t("当日异动原因")}>
          {panels.anomalyList?.item?.length ? <DataTable
            label={t("当日异动原因")} rows={panels.anomalyList.item.slice(0, 15)} rowKey={(_, index) => String(index)} height="list"
            columns={[
              { header: t("股票"), cell: ({ stock_name: name, thscode }) => name ?? thscode ?? "—" },
              { header: t("标签"), short: true, cell: ({ tag_name: tag }) => tag ?? "—" },
              { header: t("解读"), cell: ({ analysis_content: text }) => text ?? "—" },
            ]}
          /> : <p>{t("没有取到异动解读。")}</p>}
        </MarketPanel>
      </div>
    </>
  );
}
