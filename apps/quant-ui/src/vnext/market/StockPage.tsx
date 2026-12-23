import { useMemo, useState, type FormEvent } from "react";
import { ChartLine } from "@phosphor-icons/react";
import { useSearchParams } from "react-router-dom";
import type { KlineBar } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatCompact, formatNumber, formatPercent } from "../../utils/format";
import { ActionableState, WorkbenchHeader, WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { MarketCandlestickChart } from "./MarketCandlestickChart";
import { buildMarketAnalytics } from "./marketAnalytics";
import { SourceState, percentPoints } from "./marketUi";

interface Ticker { symbol: string; name?: string | null }
interface StockOverview {
  symbol: string;
  name?: string | null;
  asOf?: string | null;
  adjustment: "forward" | "none" | "backward";
  snapshot: Partial<Record<"lastPrice" | "changePercent" | "open" | "high" | "low" | "prevClose" | "volume" | "amount", number | null>>;
  valuation: Partial<Record<"peTtm" | "peMrq" | "pbMrq" | "psTtm" | "pcfTtm", number | null>>;
  bars: KlineBar[];
}

const ADJUSTMENT = { forward: "前复权", backward: "后复权", none: "不复权" } as const;

function Facts({ title, note, rows }: { title: string; note?: string; rows: Array<[string, string]> }): JSX.Element {
  return (
    <section className="atlas-surface">
      <header className="atlas-surface-header"><h3>{title}</h3>{note ? <small>{note}</small> : null}</header>
      <div className="atlas-surface-body"><dl className="atlas-facts">{rows.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl></div>
    </section>
  );
}

function StockView({ symbol }: { symbol: string }): JSX.Element {
  const query = useApi<StockOverview | null>(["market-overview", symbol], `/market/stocks/${encodeURIComponent(symbol)}/overview`, { calendarDays: 420 }, { staleTime: 30_000 });
  const stock = query.data?.data;
  const history = useMemo(() => buildMarketAnalytics(stock?.bars ?? []), [stock?.bars]);
  if (!stock) return <SourceState query={query} empty={`${symbol} 没有返回行情。`} />;
  const { snapshot, valuation } = stock;
  return (
    <>
      <WorkbenchMetricStrip metrics={[
        { label: "最新价", value: formatNumber(snapshot.lastPrice ?? history.latest?.close), detail: `当日 ${percentPoints(snapshot.changePercent)}` },
        { label: "近 20 日", value: formatPercent(history.return20), detail: `波动率 ${formatPercent(history.annualizedVolatility20)}（年化）` },
        { label: "近 60 日", value: formatPercent(history.return60), detail: `最大回撤 ${formatPercent(history.maxDrawdown60)}` },
        { label: "近 120 日", value: formatPercent(history.return120) },
        { label: "近 250 日最高", value: formatNumber(history.high250), detail: `最低 ${formatNumber(history.low250)}` },
        { label: "20 日均成交额", value: formatCompact(history.averageAmount20), detail: "元" },
      ]} />
      <div className="atlas-split">
        <section className="atlas-surface" aria-labelledby="kline-title">
          <header className="atlas-surface-header"><h3 id="kline-title">{stock.name ?? stock.symbol}　{stock.symbol}</h3><small>日线，{ADJUSTMENT[stock.adjustment]}</small></header>
          <div className="atlas-surface-body">{stock.bars.length ? <MarketCandlestickChart bars={stock.bars} symbol={stock.symbol} /> : <StateView state="empty" title="没有历史日线" detail="数据方没有返回这只股票的日线。" />}</div>
        </section>
        <aside className="atlas-stack" aria-label="行情与估值">
          <Facts title="当日行情" note={stock.asOf ? `截至 ${chinaTime(stock.asOf) ?? stock.asOf}` : "时间未知"} rows={[
            ["开盘", formatNumber(snapshot.open)], ["最高", formatNumber(snapshot.high)], ["最低", formatNumber(snapshot.low)],
            ["昨收", formatNumber(snapshot.prevClose)], ["成交量", formatCompact(snapshot.volume)], ["成交额", formatCompact(snapshot.amount)],
          ]} />
          <Facts title="估值" rows={[
            ["市盈率 TTM", formatNumber(valuation.peTtm)], ["市盈率 MRQ", formatNumber(valuation.peMrq)], ["市净率 MRQ", formatNumber(valuation.pbMrq)],
            ["市销率 TTM", formatNumber(valuation.psTtm)], ["市现率 TTM", formatNumber(valuation.pcfTtm)],
          ]} />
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
  const matches = useApi<Ticker[]>(["market-search", term], term ? "/market/search" : null, { q: term, limit: 12 }, { staleTime: 60_000 });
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
      <WorkbenchHeader eyebrow="同花顺 Fuyao" title="个股图表" description="当前行情与前复权日线，只供研究。回测成交用的是另一套价格，不叠加在这张图上。" />
      <form className="market-controls" onSubmit={submit}>
        <label className="atlas-field"><span>证券代码或名称</span><input value={input} onChange={(event) => setInput(event.target.value)} placeholder="600519.SH 或 贵州茅台" autoComplete="off" /></label>
        <button type="submit" className="atlas-action" data-variant="primary">查询</button>
      </form>
      {term ? (matches.data?.data.length
        ? <div className="atlas-row" role="group" aria-label="匹配的股票">{matches.data.data.map((item) => <button type="button" className="atlas-action" key={item.symbol} onClick={() => open(item.symbol)}>{item.name ?? ""} {item.symbol}</button>)}</div>
        : <SourceState query={matches} empty={`没有找到「${term}」。`} />) : null}
      {symbol ? <StockView key={symbol} symbol={symbol} /> : <ActionableState icon={ChartLine} title="选择一只股票" detail="输入代码或名称，查看日线、区间收益和估值。" />}
    </div>
  );
}
