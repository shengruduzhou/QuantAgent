import { useMutation, useQueryClient } from "@tanstack/react-query";
import { cancelPaperOrder, type PaperAccount, type PaperCorporateAction, type PaperHolding, type PaperSubmission } from "../../api/paperAccount";
import { StateView } from "../../components/StateView";
import { PAPER_ACCOUNT_QUERY_KEY, PAPER_SUBMISSIONS_QUERY_KEY, usePaperSubmissions } from "../../hooks/usePaperAccount";
import { chinaTime, formatNumber, formatPercent, signed } from "../../utils/format";
import { t } from "../../i18n";
import { DataTable } from "../workbench/DataTable";
import { costKinds, totalCost } from "./OrderForm";

const STATE: Record<PaperSubmission["state"], { label: string; tone?: "success" | "warning" | "danger" }> = {
  waiting: { label: t("等待成交") }, filled: { label: t("已成交"), tone: "success" }, partly_filled: { label: t("部分成交"), tone: "warning" },
  not_filled: { label: t("没有成交"), tone: "warning" }, refused: { label: t("被拒绝"), tone: "danger" }, cancelled: { label: t("已撤回") },
  interrupted: { label: t("处理中断"), tone: "danger" },
};

function Outcome({ row, cancel, busy }: { row: PaperSubmission; cancel?: () => void; busy: boolean }): JSX.Element {
  return (
    <span className="paper-outcome">
      <span className="atlas-chip" data-tone={STATE[row.state].tone}>{STATE[row.state].label}</span>
      {cancel ? <button type="button" className="atlas-action" disabled={busy} aria-label={t("撤回 {0} 的委托", row.name ?? row.symbol)} onClick={cancel}>{t("撤回")}</button> : null}
      {row.fill ? <small>{t("{0} 股，每股 {1}", formatNumber(row.filledQuantity, 0), formatNumber(row.fill.price, 3))}</small> : null}
      {row.fill ? <small>{t("成本 {0}：{1}", formatNumber(totalCost(row.fill.costs)), costKinds(row.fill.costs))}</small> : null}
      {row.why ? <small>{row.why.text}</small> : null}
    </span>
  );
}

/** Every order entered here: the ones that wait first come first, because they are the newest. */
export function Submissions(): JSX.Element {
  const queryClient = useQueryClient();
  const query = usePaperSubmissions();
  const cancel = useMutation({
    mutationFn: cancelPaperOrder,
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: PAPER_SUBMISSIONS_QUERY_KEY });
      void queryClient.invalidateQueries({ queryKey: PAPER_ACCOUNT_QUERY_KEY });
    },
  });
  const rows = query.isError ? undefined : query.data?.data;
  return (
    <section className="atlas-surface" aria-labelledby="paper-submissions-title">
      <header className="atlas-surface-header"><h2 id="paper-submissions-title">{t("委托与成交")}</h2><small>{t("元，北京时间")}</small></header>
      {cancel.error ? <p className="paper-warning" role="alert">{t("没有撤回：{0}", cancel.error.message)}</p> : null}
      {!rows ? <StateView state={query.isPending ? "loading" : "error"} title={query.isPending ? undefined : t("读不到委托")} detail={query.error?.message ?? t("正在读取委托。")} />
        : !rows.length ? <div className="atlas-surface-body"><p>{t("还没有委托。")}</p></div> : (
          <DataTable
            label={t("委托与成交")} rows={rows} rowKey={(row) => `${row.runId}/${row.idempotencyKey}`} height="list"
            note={(row) => `${row.symbol} · ${chinaTime(row.enteredAt) ?? t("时间未记录")}`}
            columns={[
              { header: t("证券"), cell: (row) => row.name ?? row.symbol },
              { header: t("委托"), cell: (row) => <><span className="paper-line">{row.side === "BUY" ? t("买入 {0} 股", formatNumber(row.quantity, 0)) : t("卖出 {0} 股", formatNumber(row.quantity, 0))}</span>{" "}<small>{row.limitPrice ? t("限价 {0}", formatNumber(row.limitPrice)) : t("按收盘价")}</small></> },
              { header: t("成交日"), short: true, minor: true, cell: (row) => row.session },
              { header: t("结果"), cell: (row) => <Outcome row={row} cancel={row.cancellable ? () => cancel.mutate(row) : undefined} busy={cancel.isPending} /> },
              { header: t("现金变化"), numeric: true, cell: (row) => (row.fill ? signed(row.fill.cash) : "") },
            ]}
          />
        )}
    </section>
  );
}

const direction = (value: number): "up" | "down" | undefined => (value > 0 ? "up" : value < 0 ? "down" : undefined);

/** A holding whose trading has ended: what becomes of it, and whether there is anything to do. */
function delistedText(row: PaperHolding): string {
  return row.writeOffDue ? t("{0} 已于 {1} 退市，下一个交易日按 0 核销。", row.name ?? row.symbol, row.delisted)
    : t("{0} 已于 {1} 退市，没有退市整理期的公告。持有人得到了什么（换股、现金，还是转到退市板块）本机没有记录，所以不核销，一直按最后收盘价计值，可能偏高。它不影响其他委托，你在这里没有要做的事。", row.name ?? row.symbol, row.delisted);
}

export function Holdings({ account: { holdings, progress } }: { account: PaperAccount }): JSX.Element {
  const old = (row: PaperHolding): boolean => row.priceDate !== progress.closedSession;
  return (
    <section className="atlas-surface" aria-labelledby="paper-holdings-title">
      <header className="atlas-surface-header"><h2 id="paper-holdings-title">{t("持仓")}</h2>{progress.closedSession ? <small>{t("{0} 收盘，元", progress.closedSession)}</small> : null}</header>
      <DataTable
        label={t("持仓")} rows={holdings} rowKey={(row) => row.symbol} note={(row) => [row.symbol, row.industry].filter(Boolean).join(" · ")}
        columns={[
          { header: t("证券"), cell: (row) => row.name ?? row.symbol },
          { header: t("股数"), numeric: true, cell: (row) => formatNumber(row.shares, 0) },
          { header: t("成本价"), numeric: true, minor: true, cell: (row) => formatNumber(row.averageCost, 3) },
          { header: t("收盘价"), numeric: true, cell: (row) => (row.price === null ? t("没有行情") : <>{formatNumber(row.price)}{old(row) ? <>{" "}<small>{t("没有新价格，按最后收盘价（{0}）", row.priceDate)}</small></> : null}</>) },
          { header: t("市值"), numeric: true, cell: (row) => (row.value === null ? t("未测量") : formatNumber(row.value)) },
          { header: t("浮动盈亏"), numeric: true, cell: (row) => (row.profit === null ? t("未测量") : <span data-market={direction(row.profit)}>{signed(row.profit)}</span>) },
          { header: t("占净值"), numeric: true, cell: (row) => (row.weight === null ? t("未测量") : formatPercent(row.weight, 1)) },
        ]}
      />
      <div className="atlas-surface-body">
        {holdings.filter((row) => row.writeOffDue || (row.delisted && !progress.delistingNoticesError)).map((row) => <p key={row.symbol}>{delistedText(row)}</p>)}
        <p>{t("分红和送转在除权除息日入账。要知道那天有没有，当天收盘后须手工运行 scripts/u0_eod_snapshot.py capture --allow-network，再运行 scripts/u0_pit_intervals.py dividends --held --allow-network；缺了需要的数据，账户就停在前一天。")}</p>
      </div>
    </section>
  );
}

function Booked({ row }: { row: PaperCorporateAction }): JSX.Element {
  if (row.basis === "delisting_writeoff") return <>{t("按 0 核销 {0} 股", formatNumber(row.shares, 0))}{" "}<small>{t("{0} 退市，按最后收盘价值 {1} 元", row.delistedOn, row.close === null ? t("未测量") : formatNumber(row.shares * row.close))}</small></>;
  if (row.basis === "factor_value_equivalent") return <>{t("按价值记账")}{" "}<small>{t("没有对得上的分红送转记录，价格的变动折成现金，不扣红利税")}</small></>;
  return <>{row.newShares ? t("新股 {0} 股", formatNumber(row.newShares, 0)) : t("分红")}{" "}<small>{t("除权前持有 {0} 股", formatNumber(row.shares, 0))}</small></>;
}

/** What changed the account without an order: with the orders above it adds up to the cash. */
export function CorporateActions({ rows }: { rows: PaperCorporateAction[] }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="paper-actions-title">
      <header className="atlas-surface-header"><h2 id="paper-actions-title">{t("除权除息与核销")}</h2><small>{t("元")}</small></header>
      <DataTable
        label={t("除权除息与核销")} rows={rows} rowKey={(row) => `${row.symbol}/${row.session}/${row.basis}`} note={(row) => row.symbol} height="list"
        columns={[
          { header: t("证券"), cell: (row) => row.name ?? row.symbol },
          { header: t("日期"), short: true, cell: (row) => row.session },
          { header: t("入账"), cell: (row) => <Booked row={row} /> },
          { header: t("现金变化"), numeric: true, cell: (row) => (row.cash ? signed(row.cash) : "") },
        ]}
      />
      <div className="atlas-surface-body"><p>{t("已实现盈亏包含税前的分红，红利税在卖出时扣。退市整理期结束时还持有的股票一律按 0 计，与评估器的规则相同。")}</p></div>
    </section>
  );
}
