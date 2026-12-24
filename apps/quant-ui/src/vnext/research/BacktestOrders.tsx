import { useState, type FormEvent } from "react";
import type { BacktestTrades } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { formatNumber } from "../../utils/format";
import { t } from "../../i18n";

const STATUS: Record<string, string> = { filled: t("成交"), partial: t("部分成交"), rejected: t("拒绝"), cancelled: t("撤单") };
const REASON: Record<string, string> = {
  insufficient_cash: t("现金不足"),
  limit_up_no_buy: t("涨停买不进"),
  limit_down_no_sell: t("跌停卖不出"),
  suspended: t("停牌"),
};
const ACTION = { BUY: t("买入"), SELL: t("卖出"), UNKNOWN: t("方向未记录") } as const;
const PAGE_SIZE = 50;

const amount = (value: number | null, digits = 0): string => (value === null ? t("未记录") : formatNumber(value, digits));

/** The orders a backtest actually placed, including the ones it could not fill. */
export function BacktestOrders({ backtestId }: { backtestId: string }): JSX.Element {
  const [draft, setDraft] = useState("");
  const [symbol, setSymbol] = useState("");
  const [page, setPage] = useState(1);
  const query = useApi<BacktestTrades>(["backtest-trades", backtestId], `/backtests/${backtestId}/trades`, { symbol: symbol || null, page, pageSize: PAGE_SIZE });
  const orders = query.data?.data;
  const filter = (event: FormEvent): void => {
    event.preventDefault();
    setSymbol(draft.trim().toUpperCase());
    setPage(1);
  };
  return (
    <section className="atlas-surface" aria-labelledby="backtest-orders-title">
      <header className="atlas-surface-header"><h2 id="backtest-orders-title">{t("委托与成交")}</h2><small>{orders?.outcomes.map((item) => `${STATUS[item.status] ?? item.status}${item.reason ? t("（{0}）", REASON[item.reason] ?? item.reason) : ""} ${formatNumber(item.count, 0)}`).join(t("，"))}</small></header>
      <div className="atlas-surface-body atlas-stack">
        <form className="atlas-row" onSubmit={filter}>
          <label className="atlas-field"><span>{t("证券代码")}</span><input value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="600519.SH" /></label>
          <button type="submit" className="atlas-action">{t("筛选")}</button>
        </form>
        {query.isPending ? <StateView state="loading" detail={t("正在读取委托记录。")} />
          : !orders ? <StateView state="error" title={t("读不到委托记录")} detail={query.error?.message ?? t("接口没有返回内容。")} />
            : !orders.items.length ? <StateView state="empty" title={symbol ? t("这次回测没有 {0} 的委托", symbol) : t("没有委托记录")} detail={orders.issues[0]?.message ?? t("换一个证券代码，或清空筛选。")} />
              : (
                <>
                  <div className="atlas-scroll-x orders-table" tabIndex={0} role="group" aria-label={t("委托明细")}>
                    <table className="atlas-grid">
                      <thead><tr><th scope="col">{t("日期")}</th><th scope="col">{t("证券")}</th><th scope="col">{t("方向")}</th><th scope="col">{t("结果")}</th><th scope="col" className="num">{t("价格")}</th><th scope="col" className="num">{t("数量")}</th><th scope="col" className="num">{t("金额")}</th><th scope="col" className="num">{t("已实现盈亏")}</th></tr></thead>
                      <tbody>{orders.items.map((order) => (
                        <tr key={order.id}>
                          <td>{order.datetime.slice(0, 10)}</td>
                          <td>{order.name ?? order.symbol} <small>{order.name ? order.symbol : ""}</small></td>
                          <td>{ACTION[order.action]}</td>
                          <td>{STATUS[order.status ?? ""] ?? order.status ?? t("未记录")}{order.reason ? t("：{0}", REASON[order.reason] ?? order.reason) : ""}</td>
                          <td className="num">{amount(order.price, 2)}</td>
                          <td className="num">{amount(order.quantity)}</td>
                          <td className="num">{amount(order.amount)}</td>
                          <td className="num">{order.pnl === null ? "—" : formatNumber(order.pnl, 0)}</td>
                        </tr>
                      ))}</tbody>
                    </table>
                  </div>
                  <div className="atlas-row">
                    <button type="button" className="atlas-action" disabled={page === 1} onClick={() => setPage(page - 1)}>{t("上一页")}</button>
                    <span>{t("第 {0} 页，共 {1} 笔", page, orders.total === null ? t("更多") : formatNumber(orders.total, 0))}</span>
                    <button type="button" className="atlas-action" disabled={!orders.hasNext} onClick={() => setPage(page + 1)}>{t("下一页")}</button>
                  </div>
                </>
              )}
      </div>
    </section>
  );
}
