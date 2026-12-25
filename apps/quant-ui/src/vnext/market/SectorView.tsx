import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../../components/EChart";
import { useApi } from "../../hooks/useApi";
import { useTimeWindow } from "../../hooks/useTimeWindow";
import { useVNextChartPalette } from "../theme";
import { WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { DataTable } from "../workbench/DataTable";
import { MarketPanel, Move, SourceState, money, timeFromMs } from "./marketUi";
import { t } from "../../i18n";

interface Catalog { items: Array<{ thscode: string; name: string }> }
interface Snapshot { symbol: string; name?: string | null; changePercent?: number | null; amount?: number | null }
interface Overview { bars: Array<{ datetime: string; close: number }>; constituentCount: number; snapshots: Snapshot[] }

export function SectorView(): JSX.Element {
  const palette = useVNextChartPalette();
  const [tag, setTag] = useState("industry");
  const [selected, setSelected] = useState("");
  const catalog = useApi<Catalog>(["market-index-catalog", tag], "/market/indexes", { tag }, { staleTime: 10 * 60_000 });
  const items = catalog.data?.data?.items;
  const overview = useApi<Overview>(["market-index-overview", selected], selected ? `/market/indexes/${encodeURIComponent(selected)}/overview` : null, { calendarDays: 180 }, { staleTime: 60_000 });
  const data = overview.data?.data;

  useEffect(() => {
    if (items?.length && !items.some((item) => item.thscode === selected)) setSelected(items[0].thscode);
  }, [items, selected]);

  const bars = data?.bars;
  const dates = useMemo(() => (bars ?? []).map((bar) => bar.datetime.slice(0, 10)), [bars]);
  const { time } = useTimeWindow(dates, { series: selected });
  const option = useMemo<EChartsOption>(() => ({
    animation: false,
    tooltip: { trigger: "axis" },
    grid: { left: 52, right: 40, top: 16, bottom: 52 },
    xAxis: { type: "category", data: dates },
    yAxis: { type: "value", scale: true },
    series: [{ name: t("收盘"), type: "line", showSymbol: false, data: (bars ?? []).map((bar) => bar.close), lineStyle: { color: palette.primary, width: 2 }, itemStyle: { color: palette.primary } }],
  }), [bars, dates, palette.primary]);

  if (!items?.length) return <SourceState query={catalog} empty={t("板块目录是空的。")} />;
  // A constituent without a quote is unmeasured, not flat.
  const quoted = (data?.snapshots ?? []).filter((row) => typeof row.changePercent === "number");
  const up = quoted.filter((row) => (row.changePercent as number) > 0).length;
  const down = quoted.filter((row) => (row.changePercent as number) < 0).length;
  const ranked = [...quoted].sort((a, b) => (b.changePercent as number) - (a.changePercent as number));
  return (
    <>
      <div className="market-controls">
        <label className="atlas-field"><span>{t("目录")}</span><select value={tag} onChange={(event) => { setTag(event.target.value); setSelected(""); }}><option value="industry">{t("同花顺行业")}</option><option value="cn_concept">{t("A 股概念")}</option></select></label>
        <label className="atlas-field"><span>{t("板块")}</span><select value={selected} onChange={(event) => setSelected(event.target.value)}>{items.map((item) => <option value={item.thscode} key={item.thscode}>{item.name} · {item.thscode}</option>)}</select></label>
      </div>
      {data ? (
        <>
          <WorkbenchMetricStrip metrics={[
            { label: t("当前成分"), value: String(data.constituentCount), detail: selected },
            { label: t("上涨 / 下跌"), value: quoted.length ? `${up} / ${down}` : "—", detail: t("{0} 只成分中 {1} 只有报价", data.constituentCount, quoted.length) },
            { label: t("指数最后日期"), value: data.bars.at(-1)?.datetime.slice(0, 10) ?? "—", detail: t("日线") },
          ]} />
          <div className="market-columns">
            <MarketPanel title={t("板块指数走势")} note={t("日线收盘")}>{data.bars.length ? <EChart option={option} time={time} className="market-chart" ariaLabel={t("板块指数日线收盘走势")} /> : <p>{t("没有取到指数日线。")}</p>}</MarketPanel>
            <MarketPanel title={t("成分涨跌")} note={t("当前成分，读取于 {0}", timeFromMs(overview.dataUpdatedAt))}>{ranked.length ? <DataTable
              label={t("成分涨跌")} rows={ranked.slice(0, 40)} rowKey={({ symbol }) => symbol} note={({ symbol }) => <code>{symbol}</code>} height="list" cards={false}
              columns={[
                { header: t("股票"), cell: ({ name }) => name ?? "—" },
                { header: t("涨跌幅"), numeric: true, cell: ({ changePercent }) => <Move value={changePercent} /> },
                { header: t("成交额（元）"), numeric: true, cell: ({ amount }) => money(amount) },
              ]}
            /> : <p>{t("没有取到成分报价。")}</p>}</MarketPanel>
          </div>
        </>
      ) : <SourceState query={overview} empty={t("这个板块没有返回数据。")} />}
    </>
  );
}
