import type { EChartsOption } from "echarts";
import { useMemo, useRef, useState, type CSSProperties } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useIndustry, useMarketDay, type MarketDay, type MarketSession, type StockDay } from "../../api/dashboard";
import { EChart } from "../../components/EChart";
import { tooltipLines } from "../../components/tooltip";
import { gap, t } from "../../i18n";
import { chinaToday, formatAmount, formatCompact, formatNumber, signed } from "../../utils/format";
import { useVNextChartPalette, type VNextChartPalette } from "../theme";
import { useOpened } from "../workbench/bring";
import { DataTable } from "../workbench/DataTable";
import { SegmentedTabs } from "../workbench/InstitutionalWorkbench";
import { Path } from "../workbench/parts";
import { Panel } from "./Panel";

/** A median move of this size gets the full colour. */
const FULL_HEAT = 0.04;
const UP = t("上涨家数");
const DOWN = t("下跌家数（向下画）");
const VALUE = t("成交额（元）");

const move = (value: number | null, digits = 2): string => (value === null ? "—" : `${signed(value * 100, digits)}%`);
const direction = (value: number | null): "up" | "down" | "flat" => (!value ? "flat" : value > 0 ? "up" : "down");
const known = (value: number | null): string => (value === null ? t("未知") : formatNumber(value, 0));

function breadthOption(sessions: MarketSession[], palette: VNextChartPalette): EChartsOption {
  const dates = sessions.map((day) => day.date);
  const axis = { type: "category" as const, data: dates, axisTick: { show: false } };
  return {
    animation: false,
    legend: { top: 0, left: 0, itemWidth: 10, itemHeight: 10, data: [UP, DOWN] },
    grid: [{ left: 48, right: 8, top: 30, height: 150 }, { left: 48, right: 8, top: 216, height: 52 }],
    axisPointer: { link: [{ xAxisIndex: "all" }] },
    tooltip: {
      trigger: "axis", axisPointer: { type: "shadow" },
      formatter: (points: unknown) => {
        const day = sessions[(points as Array<{ dataIndex: number }>)[0]?.dataIndex ?? 0];
        return tooltipLines(day.date, [t("上涨 {0}，下跌 {1}，平盘 {2}", day.up, day.down, day.flat), t("涨停 {0}，跌停 {1}", known(day.limitUp), known(day.limitDown)),
          t("涨跌幅中位数 {0}", move(day.median)), t("成交额 {0}元", formatAmount(day.valueTraded))]);
      },
    },
    xAxis: [{ ...axis, gridIndex: 0, axisLabel: { show: false } }, { ...axis, gridIndex: 1, axisLabel: { formatter: (date: string) => date.slice(5) } }],
    yAxis: [
      { type: "value", gridIndex: 0, splitNumber: 4, axisLabel: { formatter: (value: number) => formatNumber(Math.abs(value), 0) } },
      { type: "value", gridIndex: 1, splitNumber: 1, name: VALUE, nameGap: 6, nameTextStyle: { align: "left" }, axisLabel: { formatter: (value: number) => formatCompact(value) } },
    ],
    series: [
      { name: UP, type: "bar", stack: "breadth", barCategoryGap: "28%", itemStyle: { color: palette.positive, borderRadius: [2, 2, 0, 0] }, data: sessions.map((day) => day.up) },
      { name: DOWN, type: "bar", stack: "breadth", itemStyle: { color: palette.negative, borderRadius: [0, 0, 2, 2] }, data: sessions.map((day) => -day.down) },
      { name: VALUE, type: "bar", xAxisIndex: 1, yAxisIndex: 1, barCategoryGap: "28%", itemStyle: { color: palette.primary, borderRadius: [2, 2, 0, 0] }, data: sessions.map((day) => day.valueTraded) },
    ],
  };
}

function Figures({ day, valueBefore }: { day: MarketSession; valueBefore: number | null | undefined }): JSX.Element {
  const change = day.valueTraded !== null && valueBefore ? day.valueTraded / valueBefore - 1 : null;
  return (
    <dl className="ops-figures">
      <div><dt>{t("上涨 / 下跌")}</dt><dd><span data-market="up">{formatNumber(day.up, 0)}</span> / <span data-market="down">{formatNumber(day.down, 0)}</span></dd></div>
      <div><dt>{t("涨停 / 跌停")}</dt><dd><span data-market="up">{known(day.limitUp)}</span> / <span data-market="down">{known(day.limitDown)}</span></dd></div>
      <div><dt>{t("涨跌幅中位数")}</dt><dd data-market={direction(day.median)}>{move(day.median)}</dd></div>
      <div><dt>{t("成交额（元）")}</dt><dd>{formatAmount(day.valueTraded)}{change === null ? null : <small>{t("比前一日 {0}", move(change, 1))}</small>}</dd></div>
    </dl>
  );
}

/** Rows of a list shown before anybody asks for more. */
const FIRST = 10;

function StockTable({ label, rows }: { label: string; rows: StockDay[] }): JSX.Element {
  const [all, setAll] = useState(false);
  return (
    <>
    <DataTable
      label={label} rows={all ? rows : rows.slice(0, FIRST)} rowKey={({ symbol }) => symbol} note={({ symbol }) => <code>{symbol}</code>} height="list" cards={false}
      columns={[
        { header: t("股票"), cell: ({ name, symbol }) => <Link to={`/stock-replay?symbol=${symbol}`}>{name ?? symbol}</Link> },
        { header: t("收盘价"), numeric: true, cell: ({ close }) => formatNumber(close) },
        { header: t("涨跌幅"), numeric: true, cell: ({ change }) => <span data-market={direction(change)}>{move(change)}</span> },
        { header: t("成交额（元）"), numeric: true, minor: true, cell: ({ valueTraded }) => formatAmount(valueTraded) },
      ]}
    />
    {rows.length > FIRST && !all ? <button type="button" className="atlas-action" onClick={() => setAll(true)}>{t("显示全部 {0} 只", rows.length)}</button> : null}
    </>
  );
}

const ORDERS = [{ id: "gain", label: t("涨幅大的在前") }, { id: "fall", label: t("跌幅大的在前") }] as const;

/** They come with the largest gain first. A stock without a change stands last in both orders. */
function fallsFirst(rows: StockDay[]): StockDay[] {
  return [...rows.filter(({ change }) => change !== null).reverse(), ...rows.filter(({ change }) => change === null)];
}

function Industries({ industries }: { industries: MarketDay["industries"] }): JSX.Element {
  const [search, setSearch] = useSearchParams(); // a stock's page leads to its industry here
  const open = search.get("industry");
  const put = (field: "industry" | "order", value: string | null): void => setSearch((last) => { const next = new URLSearchParams(last); if (value) next.set(field, value); else next.delete(field); return next; }, { replace: true });
  const stocks = useIndustry(open);
  const pressed = useOpened("industry-stocks", open);
  const tiles = useRef<HTMLUListElement>(null);
  if (!industries) return <p>{t("读不到行业分类，不显示行业涨跌。")}</p>;
  const opened = industries.rows.find(({ name }) => name === open);
  const label = opened?.label ?? open;
  // The way the industry went, until somebody chooses; the choice stays for the next industry.
  const order = ORDERS.find(({ id }) => id === search.get("order"))?.id ?? ((opened?.median ?? 0) < 0 ? "fall" : "gain");
  const title = t("{0}的股票", label);
  const press = (name: string, tile: Element): void => {
    put("industry", open === name ? null : name);
    if (open !== name) pressed(name, tile);
  };
  const close = (): void => {
    tiles.current?.querySelector<HTMLElement>('[aria-expanded="true"]')?.focus(); // the button that was pressed goes away
    put("industry", null);
  };
  return (
    <>
      <ul className="ops-heat" ref={tiles} aria-label={t("各行业涨跌幅中位数")}>
        {industries.rows.map((row) => (
          <li key={row.name}>
            <button type="button" data-market={direction(row.median)} style={{ "--heat": Math.min(Math.abs(row.median ?? 0) / FULL_HEAT, 1) } as CSSProperties} aria-expanded={open === row.name}
              title={t("{0}：{1} 只里 {2} 只上涨，成交额 {3}", row.label, row.stocks, row.up, formatAmount(row.valueTraded))} onClick={(event) => press(row.name, event.currentTarget)}>
              <span>{row.label}</span><strong>{move(row.median)}</strong><small>{t("{0}/{1} 上涨", row.up, row.stocks)}</small>
            </button>
          </li>
        ))}
      </ul>
      {open ? (
        <div id="industry-stocks" role="group" aria-label={title}>
          <div className="ops-whom atlas-row">
            <strong>{title}</strong>
            <SegmentedTabs label={t("排列顺序")} items={[...ORDERS]} active={order} onChange={(next) => put("order", next)} />
            <button type="button" className="atlas-action" onClick={close}>{t("收起")}</button>
          </div>
          {stocks.data?.data ? <StockTable key={open} label={title} rows={order === "fall" ? fallsFirst(stocks.data.data) : stocks.data.data} /> : <p role={stocks.error ? "alert" : "status"}>{stocks.isPending ? t("正在读取。") : t("读不到{0}：{1}", label, stocks.error?.message ?? t("没有股票"))}</p>}
        </div>
      ) : null}
    </>
  );
}

/** How far the tracked stocks reach. They are a session behind every evening; more than that is no habit but a fault. */
function behindBy({ date, sessionsBehind, pricesOn }: MarketDay["tracked"], newest: string): string {
  if (sessionsBehind === null) return t("到 {0}。本机的交易日历不含 {1}，不知道缺几个交易日。", date, newest);
  if (sessionsBehind > 1) return t("到 {0}，缺最近 {1} 个交易日。平时只缺最近一个；原因见每日流水线。", date, sessionsBehind);
  return chinaToday() > pricesOn ? t("到 {0}。{1} 的行情本该在 {2} 中午补进来，还没有；原因见每日流水线。", date, newest, pricesOn)
    : t("到 {0}。{1} 的行情在 {2} 中午补进来。", date, newest, pricesOn);
}

/** What the market did on its newest session: the whole market where that has a closing snapshot, else the stocks tracked here;
 *  beside it the last sessions of the tracked stocks. Each part names its population and its day. It says nothing about any strategy,
 *  so the blinded test stays blind. */
export function MarketToday({ link }: { link?: [string, string] }): JSX.Element {
  const query = useMarketDay();
  const palette = useVNextChartPalette();
  const day = query.data?.data;
  const option = useMemo(() => breadthOption(day?.sessions ?? [], palette), [day, palette]);
  const latest = day?.sessions?.at(-1);
  if (!day || !latest) {
    return <Panel id="market" title={t("市场")}><p className="ops-body">{query.isPending ? t("正在读取。") : query.error ? t("读不到市场概况：{0}", query.error.message) : t("本机没有日行情面板，无法计算市场概况。")}</p></Panel>;
  }
  const { wholeMarket, tracked, industries } = day;
  const stocks = formatNumber(tracked.stocks, 0);
  return (
    <Panel id="market" title={t("市场")} note={day.date} link={link}>
      {wholeMarket ? (
        <>
          <h3 className="ops-whom">{t("全市场 {0} 只", formatNumber(wholeMarket.stocks, 0))}</h3>
          <Figures day={wholeMarket} valueBefore={wholeMarket.valueTradedBefore} />
        </>
      ) : null}
      <div className="ops-market">
        <div>
          <h3 className="ops-whom">{tracked.without.length ? t("本机跟踪的 {0} 只：没有{1}", stocks, tracked.without.join(t("、"))) : t("本机跟踪的 {0} 只", stocks)}</h3>
          {wholeMarket ? null : <><p className="ops-body">{t("这一天没有可用的全市场收盘快照，下面的数字不代表全市场。")}</p><Figures day={latest} valueBefore={day.sessions.at(-2)?.valueTraded} /></>}
          {tracked.date < day.date ? <p className="ops-body">{behindBy(tracked, day.date)}</p> : null}
          <EChart option={option} className="ops-breadth" ariaLabel={t("跟踪的股票最近 {0} 个交易日每天的上涨家数、下跌家数和成交额", day.sessions.length)} />
        </div>
        <div>
          <h4 id="industries">{wholeMarket ? t("全市场各行业的涨跌幅中位数，点开看股票") : t("行业涨跌幅中位数，点开看股票")}</h4>
          <Industries industries={industries} />
          <details className="ops-more">
            <summary>{t("成交额最大的 {0} 只", day.mostTraded.length)}</summary>
            <StockTable label={t("成交额最大的股票")} rows={day.mostTraded} />
          </details>
        </div>
      </div>
      <p className="ops-foot">
        {[wholeMarket ? t("全市场的数字来自腾讯收盘快照里当天有成交的股票，涨跌按交易所公布的前收盘价。") : "", t("本机跟踪的股票价格不复权，除权当天算作下跌。"),
          industries ? t("行业按截至 {0} 的申万一级分类。", industries.asOf ?? "—") : "", industries?.unclassified ? t("另有 {0} 只不在这份分类里，行业未知。", industries.unclassified) : ""].filter(Boolean).join(gap)}
        {" "}{wholeMarket ? <><Path>{wholeMarket.sourcePath}</Path>{" "}</> : null}<Path>{day.sourcePath}</Path>
      </p>
    </Panel>
  );
}
