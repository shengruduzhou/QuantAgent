import { useMemo, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { ChartLine, MagnifyingGlass } from "@phosphor-icons/react";
import { Link, useSearchParams } from "react-router-dom";
import type { IndustryDay } from "../../api/dashboard";
import type { KlineBar } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { beijingTime, chinaTime, chinaToday, formatCompact, formatNumber, formatPercent } from "../../utils/format";
import { ActionableState, WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { FormulaCautions, FormulaPicker, FormulaResults, useFormulas } from "./FormulaSection";
import { amounts, MarketCandlestickChart, type ExDate } from "./MarketCandlestickChart";
import { SignalTable } from "./SignalTable";
import { FULL_CODE, StockSearch } from "./StockSearch";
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
  /** What this machine holds says these: of the newest session. Null: no dated evidence. */
  flags?: { st: boolean | null; limit: "up" | "down" | "none" | null };
  /** The last of its stored bars; the newest price may be a session ahead of it. Null: a stock without stored bars. */
  barsThrough?: string | null;
  industry?: (IndustryDay & { date: string }) | null;
  /** The last day of the classification; null when it cannot be read. */
  industryAsOf?: string | null;
  /** Present when the bars are this machine's own history since listing: up to which day the adjustment factors reach. */
  factorsThrough?: string | null;
  /** What has to be said of those prices. */
  priceNotes?: string[];
  exDates?: ExDate[];
  doubtfulDays?: string[];
  /** Null or absent for a stock with a bar on the market's last day. */
  trading?: { state: "delisted" | "halted"; lastDay: string; since: string | null; marketDay: string } | null;
}

const ADJUSTMENT = { forward: t("前复权"), backward: t("后复权"), none: t("不复权") } as const;

const LIMIT = { up: t("涨停"), down: t("跌停"), none: t("没有涨停或跌停") } as const;

/** What the exchange said of the newest session this machine holds: whether it is an ST stock, and at a price limit. */
function Flags({ stock }: { stock: StockOverview | null | undefined }): JSX.Element {
  if (!stock?.flags) return <p>{t("本机的日行情里没有这只股票，不知道它是不是 ST、有没有涨停或跌停。")}</p>;
  const { st, limit } = stock.flags;
  return (
    <>
      <span className="atlas-chip" data-tone={st === false ? undefined : "warning"}>{st === null ? t("ST：没有带日期的证据") : st ? t("ST：是") : t("ST：否")}</span>
      <span className="atlas-chip" data-market={limit === "none" ? undefined : limit}>{limit ? LIMIT[limit] : t("涨停或跌停：未知")}</span>
      <small>{t("{0} 收盘", stock.asOf)}</small>
      {stock.trading ? null : <Industry stock={stock} />}
    </>
  );
}

/** The stock's industry on the newest session, with the way to its other stocks. One that nobody has classed is in some industry all the same. */
function Industry({ stock: { industry, industryAsOf } }: { stock: StockOverview }): JSX.Element {
  if (!industry) return <small>{industryAsOf ? t("行业：未知，截至 {0} 的申万分类里没有它", industryAsOf) : t("行业：未知，读不到行业分类")}</small>;
  const { name, label, date, median, up, stocks } = industry;
  return <Link className="ops-link" to={`/?industry=${encodeURIComponent(name)}#industries`}>{t("行业：{0}，{1} 涨跌幅中位数 {2}，{4} 只里 {3} 只上涨", label, date.slice(5), median === null ? t("未知") : percentPoints(median * 100), up, stocks)}</Link>;
}

function Facts({ title, note, rows, children }: { title: string; note?: string; rows: Array<[string, string]>; children?: ReactNode }): JSX.Element {
  return (
    <section className="atlas-surface">
      <header className="atlas-surface-header"><h2>{title}</h2>{note ? <small>{note}</small> : null}</header>
      <div className="atlas-surface-body"><dl className="atlas-facts">{rows.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>{children}</div>
    </section>
  );
}

/** Without a key: what the bars are, and what only the key gives. */
function priceAndKey(unadjusted: boolean, bars: string, key: JSX.Element): ReactNode {
  return unadjusted ? tx("{0}不复权：除权当天出现缺口，区间收益和回撤也受影响。实时价格和估值要先{1}。", bars, key) : tx("{0}实时价格和估值要先{1}。", bars, key);
}

const move = (fraction: number | null): string => (fraction === null ? t("暂无") : percentPoints(fraction * 100));

/** `head`: the page's header row, beside the search field, where the stock is named with its newest price. */
function StockView({ symbol, head }: { symbol: string; head: HTMLElement | null }): JSX.Element {
  const path = `/market/stocks/${encodeURIComponent(symbol)}`;
  const live = useApi<StockOverview | null>(["market-overview", symbol], `${path}/overview`, { calendarDays: 420 }, { staleTime: 30_000 });
  const keyless = live.data?.issues?.some(({ code }) => code === "source_not_connected") ?? false;
  const local = useApi<StockOverview | null>(["market-local", symbol], `${path}/local`, undefined, { staleTime: 120_000 });
  const unheld = keyless && local.data?.data === null; // only the key helps then, so the live source gives its reason
  const query = keyless && !unheld ? local : live;
  // Candles, returns and formulas are one history: this machine's own where it has one, also when a source gives the newest price.
  const held = local.data?.data?.factorsThrough === undefined ? null : local.data.data;
  const answered = query.data?.data;
  const stock = useMemo(() => (answered && held ? { ...answered, bars: held.bars, adjustment: held.adjustment, factorsThrough: held.factorsThrough,
    priceNotes: held.priceNotes, barsThrough: held.barsThrough, exDates: held.exDates, doubtfulDays: held.doubtfulDays } : answered), [answered, held]);
  const formulas = useFormulas(symbol, held !== null);
  const [jump, setJump] = useState<{ date: string; at: number } | null>(null);
  const history = useMemo(() => buildMarketAnalytics(stock?.bars ?? []), [stock?.bars]);
  const nowhere = local.data?.issues?.find(({ code }) => code === "unknown_symbol")?.message; // no key would help
  if (!stock && nowhere && !query.isPending) return <ActionableState icon={MagnifyingGlass} title={t("没有找到这个代码")} detail={nowhere} />;
  if (!stock) return <SourceState query={query} empty={t("{0} 没有返回行情。", symbol)} unheld={unheld} />;
  const { snapshot, valuation } = stock;
  // of this machine's own records, whichever source gives the price
  const trading = local.data?.data?.trading ?? null;
  const day = chinaTime(stock.asOf)?.slice(0, 10);
  const change = percentPoints(snapshot.changePercent);
  // The windows end with the last bar; the price above them can be of the session after it.
  const through = stock.barsThrough && stock.barsThrough < (stock.asOf ?? "") ? stock.barsThrough.slice(5) : null;
  const ended = (detail?: string): string | undefined => (!through ? detail : detail ? t("到 {0}。{1}", through, detail) : t("到 {0}", through));
  const price = formatNumber(snapshot.lastPrice ?? history.latest?.close);
  const priceName = trading ? t("最后收盘价") : t("最新价");
  const moved = day === chinaToday() ? t("今天涨跌 {0}", change) : t("{0} 涨跌 {1}", day?.slice(5) ?? t("日期未知"), change);
  const sign = Math.sign(snapshot.changePercent ?? 0);
  // a bar is restated by its factor: divided back, the close it traded at
  const tradedClose = (date: string): number | null => {
    const bar = stock.bars.find(({ datetime }) => datetime.startsWith(date));
    return bar ? Math.round((bar.close / ((bar as KlineBar & { scale?: number | null }).scale ?? 1)) * 100) / 100 : null;
  };
  const exDate = stock.exDates?.reduce<ExDate | null>((newest, one) => (!newest || one.date > newest.date ? one : newest), null);
  // figures computed on the adjusted bars say that they are
  const onAdjusted = (label: string): string => (stock.adjustment === "forward" ? t("{0}（前复权）", label) : label);
  const top = history.highClose;
  const topName = !top ? t("近 250 日最高收盘") : top.sessions >= 250 ? t("近 250 日最高收盘")
    : stock.factorsThrough !== undefined ? t("上市以来最高收盘（{0} 日）", top.sessions) : t("近 {0} 日最高收盘", top.sessions);
  return (
    <>
      {head ? createPortal(<>
        <h2>{stock.name ?? stock.symbol} <small>{stock.symbol}</small></h2>
        <span className="stock-price" data-trend={sign > 0 ? "up" : sign < 0 ? "down" : undefined}><small>{priceName}</small> <b>{price}</b> <span>{moved}</span></span>
        {trading ? <span className="atlas-chip" data-tone="danger">{trading.state === "delisted" ? t("已退市（最后交易日 {0}）", trading.lastDay) : t("停牌或没有行情（自 {0} 起）", trading.since ?? trading.lastDay)}</span> : null}
        {local.isPending ? null : <Flags stock={local.data?.data} />}
      </>, head) : null}
      <section className="atlas-surface" aria-labelledby="kline-title">
        {/* the card starts with its buttons: what the bars are is said under the chart, so that the chart begins higher */}
        <h2 id="kline-title" className="sr-only">{t("日线")}</h2>
        <div className="atlas-surface-body">
          {stock.priceNotes?.length ? <ul className="formula-said" aria-label={t("价格说明")}>{stock.priceNotes.map((note) => <li key={note}>{note}</li>)}</ul> : null}
          {stock.bars.length ? (
            <>
              <MarketCandlestickChart bars={stock.bars} symbol={stock.symbol} formulas={formulas.results} tools={<FormulaPicker {...formulas} held={held !== null} />}
                exDates={stock.exDates} doubtfulDays={stock.doubtfulDays} through={stock.factorsThrough} basis={ADJUSTMENT[stock.adjustment]} jump={jump} />
              <FormulaCautions files={formulas.files} />
            </>
          ) : <StateView state="empty" title={t("没有历史日线")} detail={keyless ? t("本机的日行情不跟踪这只股票。") : t("数据方没有返回这只股票的日线。")} />}
          <p className="formula-hint">{t("一只股票的日线和行情，只供研究。回测成交用的是另一套价格，不叠加在这张图上。")}</p>
        </div>
      </section>
      <div className="stock-below">
        <div className="stock-now">
          <Facts title={keyless ? t("最近交易日行情") : t("实时行情（同花顺）")} note={stock.asOf ? t("截至 {0}", keyless ? stock.asOf : beijingTime(stock.asOf) ?? stock.asOf) : t("时间未知")} rows={[
            [t("开盘"), formatNumber(snapshot.open)], [t("最高"), formatNumber(snapshot.high)], [t("最低"), formatNumber(snapshot.low)],
            [t("昨收"), formatNumber(snapshot.prevClose)], [t("成交量（股）"), formatCompact(snapshot.volume)], [t("成交额（元）"), formatCompact(snapshot.amount)],
          ]}>
            {exDate ? <p className="formula-hint">{amounts(exDate) ? t("最近除权除息 {0}：每 10 股{1}", exDate.date, amounts(exDate)) : t("最近除权除息 {0}：本机没有公告金额", exDate.date)}</p> : null}
          {keyless ? <p className="formula-hint"><span>{priceAndKey(stock.adjustment === "none",
              !stock.barsThrough ? t("本机没有这只股票的历史日线，只有 {0} 的收盘快照。", stock.asOf) : stock.barsThrough < (stock.asOf ?? "") ? t("日线截至 {0}；最新价来自 {1} 的收盘快照，图里还没有这一天。", stock.barsThrough, stock.asOf) : t("本机的日行情，截至 {0}。", stock.asOf),
              <Link to="/settings">{t("填写同花顺密钥")}</Link>)}</span></p> : held ? <p className="formula-hint">{t("图里的日线是本机保存的历史；实时价格在这里，来自同花顺。")}</p> : null}
          </Facts>
          <WorkbenchMetricStrip metrics={[
            { label: priceName, value: price, detail: moved },
            // a volatility of days long past would be read as the present one
            { label: onAdjusted(t("近 20 日涨跌")), value: move(history.return20), detail: ended(trading || history.annualizedVolatility20 === null ? undefined : t("波动率 {0}（年化）", formatPercent(history.annualizedVolatility20))) },
            { label: onAdjusted(t("近 60 日涨跌")), value: move(history.return60), detail: ended(t("最大回撤 {0}", formatPercent(history.maxDrawdown60))) },
            { label: onAdjusted(t("近 120 日涨跌")), value: move(history.return120), detail: ended() },
            { label: onAdjusted(topName), value: formatNumber(top?.value ?? null), detail: ended(top ? t("{0}；最新收盘距它 {1}", top.date, percentPoints(top.fromLast * 100)) : undefined) },
            { label: t("20 日均成交额（元）"), value: formatCompact(history.averageAmount20), detail: ended() },
          ]} />
        </div>
        {formulas.results.length ? <SignalTable results={formulas.results} traded={stock.adjustment === "forward" ? tradedClose : undefined} onPick={(date) => setJump((last) => ({ date, at: (last?.at ?? 0) + 1 }))} /> : null}
        {keyless ? null : <Facts title={t("估值")} rows={[
          [t("市盈率 TTM"), formatNumber(valuation.peTtm)], [t("市盈率 MRQ"), formatNumber(valuation.peMrq)], [t("市净率 MRQ"), formatNumber(valuation.pbMrq)],
          [t("市销率 TTM"), formatNumber(valuation.psTtm)], [t("市现率 TTM"), formatNumber(valuation.pcfTtm)],
        ]} />}
        <FormulaResults results={formulas.results} />
      </div>
    </>
  );
}

/** One stock's market history. The URL's `symbol` is the only selection state. */
export function StockPage(): JSX.Element {
  const [params, setParams] = useSearchParams();
  const symbol = params.get("symbol")?.trim().toUpperCase() ?? "";
  const full = FULL_CODE.test(symbol);
  const [head, setHead] = useState<HTMLElement | null>(null);
  return (
    <div className="page institutional-workbench market-page">
      <h1 className="sr-only">{t("个股图表")}</h1>
      <div className="stock-bar">
        <div className="stock-head" ref={setHead} />
        <div className="stock-find"><StockSearch symbol={symbol} onPick={(next) => setParams({ symbol: next }, { replace: symbol !== "" && !full })} /></div>
      </div>
      {full ? <StockView key={symbol} symbol={symbol} head={head} /> : symbol ? null : <ActionableState icon={ChartLine} title={t("选择一只股票")} detail={t("输入代码或名称，查看日线、区间收益和估值。")} />}
    </div>
  );
}
