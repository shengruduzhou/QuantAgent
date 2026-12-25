import { useMemo, useState, type FormEvent } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../../components/EChart";
import { useApi } from "../../hooks/useApi";
import { formatCompact } from "../../utils/format";
import { useVNextChartPalette } from "../theme";
import { WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { DataTable } from "../workbench/DataTable";
import { MarketPanel, SourceState, dateFromMs, money } from "./marketUi";
import { t } from "../../i18n";

type Row = Record<string, unknown>;
const SERIES = [
  { key: "revenue", name: t("营收") },
  { key: "profit", name: t("归母净利润") },
  { key: "cash", name: t("经营现金流") },
] as const;

interface FinancialHealth { statements: { income: Row[]; balance: Row[]; cashflow: Row[] } }

function read(row: Row | undefined, key: string): number | null {
  const value = row?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function FinancialView({ initialSymbol }: { initialSymbol: string }): JSX.Element {
  const palette = useVNextChartPalette();
  const [input, setInput] = useState(initialSymbol);
  const [symbol, setSymbol] = useState(initialSymbol);
  const query = useApi<FinancialHealth>(["market-financial-health", symbol], `/market/stocks/${encodeURIComponent(symbol)}/financial-health`, { limit: 5 }, { staleTime: 5 * 60_000 });
  const statements = query.data?.data?.statements;
  const rows = useMemo(() => [...(statements?.income ?? [])].sort((a, b) => Number(a.period_end_ms) - Number(b.period_end_ms)).map((income) => {
    const same = (list: Row[] | undefined): Row | undefined => list?.find((row) => row.period_end_ms === income.period_end_ms);
    const balance = same(statements?.balance);
    return {
      year: String(income.fiscal_year ?? dateFromMs(income.period_end_ms)),
      disclosed: dateFromMs(income.report_date_ms),
      revenue: read(income, "operating_income"),
      profit: read(income, "parent_holder_net_profit"),
      cash: read(same(statements?.cashflow), "act_cash_flow_net"),
      assets: read(balance, "assets_total"),
      liabilities: read(balance, "total_debt"),
    };
  }), [statements]);
  const latest = rows.at(-1);

  const option = useMemo<EChartsOption>(() => ({
    animation: false,
    tooltip: { trigger: "axis", valueFormatter: (value: unknown) => money(value) },
    legend: { itemWidth: 12, itemHeight: 10 },
    grid: { left: 64, right: 16, top: 36, bottom: 28 },
    xAxis: { type: "category", data: rows.map((row) => row.year) },
    yAxis: { type: "value", axisLabel: { formatter: (value: number) => formatCompact(value) } },
    series: SERIES.map(({ key, name }, index) => ({
      name,
      type: "bar" as const,
      barMaxWidth: 22,
      barGap: "12%",
      data: rows.map((row) => row[key]),
      itemStyle: { color: palette.series[index], borderRadius: [4, 4, 0, 0] },
    })),
  }), [palette.series, rows]);

  const submit = (event: FormEvent): void => {
    event.preventDefault();
    if (input.trim()) setSymbol(input.trim().toUpperCase());
  };

  return (
    <>
      <form className="market-controls" onSubmit={submit}>
        <label className="atlas-field"><span>{t("股票代码")}</span><input value={input} onChange={(event) => setInput(event.target.value)} placeholder="600519.SH" /></label>
        <button className="atlas-action" data-variant="primary" type="submit">{t("读取年报")}</button>
      </form>
      {latest ? (
        <>
          <WorkbenchMetricStrip metrics={[
            { label: t("最近年报"), value: latest.year, detail: t("披露于 {0}", latest.disclosed) },
            { label: t("营业收入"), value: money(latest.revenue), detail: t("元") },
            { label: t("归母净利润"), value: money(latest.profit), detail: t("元") },
            { label: t("经营现金流"), value: money(latest.cash), detail: t("元") },
          ]} />
          <div className="market-columns">
            <MarketPanel title={t("收入、利润与经营现金流")} note={symbol}><EChart option={option} className="market-chart" ariaLabel={t("{0} 近五年营收、净利润和经营现金流", symbol)} /></MarketPanel>
            <MarketPanel title={t("年报明细")} note={t("单位元；披露日之前不可用于回测")}><DataTable
              label={t("年报明细")} rows={rows} rowKey={({ year }) => year}
              columns={[
                { header: t("年度"), cell: ({ year }) => year },
                { header: t("披露日"), short: true, minor: true, cell: ({ disclosed }) => disclosed },
                { header: t("营收"), numeric: true, cell: ({ revenue }) => money(revenue) },
                { header: t("归母净利润"), numeric: true, cell: ({ profit }) => money(profit) },
                { header: t("经营现金流"), numeric: true, cell: ({ cash }) => money(cash) },
                { header: t("总资产"), numeric: true, cell: ({ assets }) => money(assets) },
                { header: t("总负债"), numeric: true, cell: ({ liabilities }) => money(liabilities) },
              ]}
            /></MarketPanel>
          </div>
        </>
      ) : <SourceState query={query} empty={t("{0} 没有返回年报。", symbol)} />}
    </>
  );
}
