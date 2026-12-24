import { useMemo, useState, type FormEvent } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../../components/EChart";
import { useApi } from "../../hooks/useApi";
import { useTimeWindow } from "../../hooks/useTimeWindow";
import { useVNextChartPalette } from "../theme";
import { DataTable, MarketPanel, SourceState, dateFromMs, percentPoints } from "./marketUi";
import { t } from "../../i18n";

type Row = Record<string, unknown>;
interface FundPayload { symbol: string; panels: Record<string, { item?: Row[] } | null> }

const numberOf = (value: unknown): number | null => {
  if (value === null || value === undefined || value === "") return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
};
const PERIODS = [
  ["week", t("近 1 周")], ["month", t("近 1 月")], ["tmonth", t("近 3 月")], ["hyear", t("近半年")], ["nowyear", t("今年以来")],
  ["year", t("近 1 年")], ["twoyear", t("近 2 年")], ["tyear", t("近 3 年")], ["fyear", t("近 5 年")], ["now", t("成立以来")],
] as const;
const text = (value: unknown, unit = ""): string => (value === null || value === undefined || value === "" ? "—" : `${String(value)}${unit}`);

export function FundView(): JSX.Element {
  const palette = useVNextChartPalette();
  const [fundType, setFundType] = useState("exchange");
  const [input, setInput] = useState("510300.SH");
  const [symbol, setSymbol] = useState(input);
  const query = useApi<FundPayload>(["fund-research", fundType, symbol], "/market/funds/overview", { fundType, symbol }, { staleTime: 5 * 60_000 });
  const payload = query.data?.data;
  const rows = (panel: string): Row[] => payload?.panels[panel]?.item ?? [];
  const nav = useMemo(() => [...(payload?.panels.nav?.item ?? [])]
    .map((row) => ({ at: numberOf(row.nav_date), unit: numberOf(row.unit_nav), adjusted: numberOf(row.adj_nav) }))
    .sort((a, b) => (a.at ?? 0) - (b.at ?? 0)), [payload]);
  const dates = useMemo(() => nav.map((row) => dateFromMs(row.at)), [nav]);
  const { time } = useTimeWindow(dates, { series: symbol });
  const option = useMemo<EChartsOption>(() => ({
    animation: false,
    tooltip: { trigger: "axis" },
    legend: { show: true },
    grid: { left: 52, right: 40, top: 36, bottom: 52 },
    xAxis: { type: "category", data: dates },
    yAxis: { type: "value", scale: true },
    series: [
      { name: t("单位净值"), type: "line", showSymbol: false, data: nav.map((row) => row.unit), lineStyle: { color: palette.series[0], width: 2 }, itemStyle: { color: palette.series[0] } },
      { name: t("复权净值"), type: "line", showSymbol: false, data: nav.map((row) => row.adjusted), lineStyle: { color: palette.series[1], width: 2 }, itemStyle: { color: palette.series[1] } },
    ],
  }), [dates, nav, palette.series]);

  const returns = rows("returns")[0];
  const submit = (event: FormEvent): void => {
    event.preventDefault();
    if (input.trim()) setSymbol(input.trim().toUpperCase());
  };

  return (
    <>
      <form className="market-controls" onSubmit={submit}>
        <label className="atlas-field"><span>{t("类型")}</span><select value={fundType} onChange={(event) => setFundType(event.target.value)}><option value="exchange">ETF / LOF</option><option value="otc">{t("场外基金")}</option><option value="reits">{t("公募 REITs")}</option></select></label>
        <label className="atlas-field"><span>{t("基金代码")}</span><input value={input} onChange={(event) => setInput(event.target.value)} /></label>
        <button className="atlas-action" data-variant="primary" type="submit">{t("读取基金")}</button>
      </form>
      {payload ? (
        <>
          {query.data?.issues?.length ? <p className="market-note" role="note">{t("部分数据没有取到：{0}", query.data.issues.map((issue) => issue.message).join(t("；")))}</p> : null}
          <div className="market-columns">
            <MarketPanel title={t("净值")} note={[rows("profile")[0]?.fund_name, payload.symbol].filter(Boolean).join(" · ")}>{nav.length ? <EChart option={option} time={time} className="market-chart" ariaLabel={t("{0} 单位净值与复权净值", payload.symbol)} /> : <p>{t("没有取到净值。")}</p>}</MarketPanel>
            <MarketPanel title={t("区间收益")} note={t("同类平均与名次由数据方给出")}>{returns ? <DataTable label={t("区间收益")} headers={[t("区间"), t("基金"), t("同类平均"), t("同类名次")]} numeric={[1, 2, 3]} rows={PERIODS.map(([key, label]) => {
              const own = numberOf(returns[`return_${key}`]);
              const peer = numberOf(returns[`peer_average_${key}`]);
              const rank = returns[`rank_${key}`];
              return [label, { text: percentPoints(own), change: own }, { text: percentPoints(peer), change: peer }, rank == null ? "—" : `${String(rank)} / ${text(returns[`rank_total_${key}`])}`];
            })} /> : <p>{t("没有取到区间收益。")}</p>}</MarketPanel>
            <MarketPanel title={t("披露重仓")} note={t("定期报告，不是实时持仓")}>{rows("holdings").length ? <DataTable label={t("披露重仓")} headers={[t("名称"), t("代码"), t("占净值"), t("报告期末")]} numeric={[2]} rows={rows("holdings").slice(0, 30).map((row) => [text(row.stock_name), text(row.thscode), text(row.hold_ratio, "%"), dateFromMs(numberOf(row.end_date_ms))])} /> : <p>{t("没有取到持仓。")}</p>}</MarketPanel>
            <MarketPanel title={t("持有人结构")}>{rows("holders").length ? <DataTable label={t("持有人结构")} headers={[t("报告期末"), t("口径"), t("机构"), t("个人"), t("户数")]} numeric={[2, 3, 4]} rows={rows("holders").map((row) => [dateFromMs(numberOf(row.report_date_ms)), row.merge_scope === "merged" ? t("合并份额") : row.merge_scope === "separate" ? t("单一份额") : "—", text(row.ins_position, "%"), text(row.psnl_rate, "%"), text(row.holder_amount)])} /> : <p>{t("没有取到持有人结构。")}</p>}</MarketPanel>
          </div>
        </>
      ) : <SourceState query={query} empty={t("{0} 没有返回基金数据。", symbol)} />}
    </>
  );
}
