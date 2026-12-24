import { useMemo, useState, type FormEvent } from "react";
import { ChartLine } from "@phosphor-icons/react";
import { Link, useSearchParams } from "react-router-dom";
import type { GlobalSearchResult, KlineBar } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatCompact, formatNumber, formatPercent } from "../../utils/format";
import { ActionableState, TruthNotice, WorkbenchHeader, WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { MarketCandlestickChart } from "./MarketCandlestickChart";
import { buildMarketAnalytics } from "./marketAnalytics";
import { SourceState, percentPoints } from "./marketUi";
import { t, tx } from "../../i18n";

interface StockOverview {
  symbol: string;
  name?: string | null;
  asOf?: string | null;
  adjustment: "forward" | "none" | "backward";
  snapshot: Partial<Record<"lastPrice" | "changePercent" | "open" | "high" | "low" | "prevClose" | "volume" | "amount", number | null>>;
  valuation: Partial<Record<"peTtm" | "peMrq" | "pbMrq" | "psTtm" | "pcfTtm", number | null>>;
  bars: KlineBar[];
}

const ADJUSTMENT = { forward: t("前复权"), backward: t("后复权"), none: t("不复权") } as const;

function Facts({ title, note, rows }: { title: string; note?: string; rows: Array<[string, string]> }): JSX.Element {
  return (
    <section className="atlas-surface">
      <header className="atlas-surface-header"><h2>{title}</h2>{note ? <small>{note}</small> : null}</header>
      <div className="atlas-surface-body"><dl className="atlas-facts">{rows.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl></div>
    </section>
  );
}

function StockView({ symbol }: { symbol: string }): JSX.Element {
  const path = `/market/stocks/${encodeURIComponent(symbol)}`;
  const live = useApi<StockOverview | null>(["market-overview", symbol], `${path}/overview`, { calendarDays: 420 }, { staleTime: 30_000 });
  const keyless = live.data?.issues?.some(({ code }) => code === "source_not_connected") ?? false;
  const local = useApi<StockOverview | null>(["market-local", symbol], keyless ? `${path}/local` : null, undefined, { staleTime: 120_000 });
  const query = keyless ? local : live;
  const stock = query.data?.data;
  const history = useMemo(() => buildMarketAnalytics(stock?.bars ?? []), [stock?.bars]);
  if (!stock) return <SourceState query={query} empty={t("{0} 没有返回行情。", symbol)} />;
  const { snapshot, valuation } = stock;
  return (
    <>
      {keyless ? <TruthNotice>{tx("本机的日行情，截至 {0}，不复权：除权当天出现缺口，区间收益和回撤也受影响。实时价格和估值要先{1}。", stock.asOf, <Link to="/settings">{t("填写同花顺密钥")}</Link>)}</TruthNotice> : null}
      <WorkbenchMetricStrip metrics={[
        { label: t("最新价"), value: formatNumber(snapshot.lastPrice ?? history.latest?.close), detail: t("当日 {0}", percentPoints(snapshot.changePercent)) },
        { label: t("近 20 日"), value: formatPercent(history.return20), detail: t("波动率 {0}（年化）", formatPercent(history.annualizedVolatility20)) },
        { label: t("近 60 日"), value: formatPercent(history.return60), detail: t("最大回撤 {0}", formatPercent(history.maxDrawdown60)) },
        { label: t("近 120 日"), value: formatPercent(history.return120) },
        { label: t("近 250 日最高"), value: formatNumber(history.high250), detail: t("最低 {0}", formatNumber(history.low250)) },
        { label: t("20 日均成交额"), value: formatCompact(history.averageAmount20), detail: t("元") },
      ]} />
      <div className="atlas-split">
        <section className="atlas-surface" aria-labelledby="kline-title">
          <header className="atlas-surface-header"><h2 id="kline-title">{t("{0}　{1}", stock.name ?? stock.symbol, stock.symbol)}</h2><small>{t("日线，{0}", ADJUSTMENT[stock.adjustment])}</small></header>
          <div className="atlas-surface-body">{stock.bars.length ? <MarketCandlestickChart bars={stock.bars} symbol={stock.symbol} /> : <StateView state="empty" title={t("没有历史日线")} detail={t("数据方没有返回这只股票的日线。")} />}</div>
        </section>
        <aside className="atlas-stack" aria-label={t("行情与估值")}>
          <Facts title={t("当日行情")} note={stock.asOf ? t("截至 {0}", keyless ? stock.asOf : chinaTime(stock.asOf) ?? stock.asOf) : t("时间未知")} rows={[
            [t("开盘"), formatNumber(snapshot.open)], [t("最高"), formatNumber(snapshot.high)], [t("最低"), formatNumber(snapshot.low)],
            [t("昨收"), formatNumber(snapshot.prevClose)], [t("成交量"), formatCompact(snapshot.volume)], [t("成交额"), formatCompact(snapshot.amount)],
          ]} />
          {keyless ? null : <Facts title={t("估值")} rows={[
            [t("市盈率 TTM"), formatNumber(valuation.peTtm)], [t("市盈率 MRQ"), formatNumber(valuation.peMrq)], [t("市净率 MRQ"), formatNumber(valuation.pbMrq)],
            [t("市销率 TTM"), formatNumber(valuation.psTtm)], [t("市现率 TTM"), formatNumber(valuation.pcfTtm)],
          ]} />}
        </aside>
      </div>
    </>
  );
}

/** One stock's market history. The URL's `symbol` is the only selection state. */
export function StockPage(): JSX.Element {
  const [params, setParams] = useSearchParams();
  const symbol = params.get("symbol")?.trim().toUpperCase() ?? "";
  const [input, setInput] = useState(symbol);
  const [term, setTerm] = useState("");
  const [shown, setShown] = useState(symbol);
  if (shown !== symbol) { // opened by a link or the back button
    setShown(symbol);
    setInput(symbol);
    setTerm("");
  }
  const matches = useApi<GlobalSearchResult>(["stock-search", term], term.length > 1 ? "/search" : null, { q: term, limit: 12 }, { staleTime: 60_000 });
  const found = matches.data?.data?.groups?.find((group) => group.type === "stock")?.items ?? [];
  const open = (next: string): void => {
    setTerm("");
    setInput(next);
    setParams({ symbol: next });
  };
  const submit = (event: FormEvent): void => {
    event.preventDefault();
    const value = input.trim();
    if (/^\d{6}\.(SH|SZ|BJ)$/i.test(value)) open(value.toUpperCase());
    else if (value) setTerm(value);
  };
  return (
    <div className="page institutional-workbench market-page">
      <WorkbenchHeader title={t("个股图表")} description={t("一只股票的日线和行情，只供研究。回测成交用的是另一套价格，不叠加在这张图上。")} />
      <form className="market-controls" onSubmit={submit}>
        <label className="atlas-field"><span>{t("证券代码或名称")}</span><input value={input} onChange={(event) => setInput(event.target.value)} placeholder={t("600519.SH 或 贵州茅台")} autoComplete="off" /></label>
        <button type="submit" className="atlas-action" data-variant="primary">{t("查询")}</button>
      </form>
      {!term ? null : found.length
        ? <div className="atlas-row" role="group" aria-label={t("匹配的股票")}>{found.map((item) => <button type="button" className="atlas-action" key={item.id} onClick={() => open(item.id)}>{item.label}</button>)}</div>
        : <p role={matches.error ? "alert" : "status"}>{matches.error?.message ?? (matches.isFetching ? t("正在搜索。") : t("没有找到「{0}」。", term))}</p>}
      {symbol ? <StockView key={symbol} symbol={symbol} /> : <ActionableState icon={ChartLine} title={t("选择一只股票")} detail={t("输入代码或名称，查看日线、区间收益和估值。")} />}
    </div>
  );
}
