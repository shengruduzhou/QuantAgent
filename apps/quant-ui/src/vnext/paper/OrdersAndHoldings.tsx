import { useEffect, useRef, useState, type ReactNode } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { cancelPaperOrder, inWords, refuses, standsAgainst, stockWords, unanswered, type PaperAccount, type PaperCorporateAction, type PaperHolding, type PaperSubmission } from "../../api/paperAccount";
import { StateView } from "../../components/StateView";
import { PAPER_ACCOUNT_QUERY_KEY, PAPER_SUBMISSIONS_QUERY_KEY, usePaperSubmissions } from "../../hooks/usePaperAccount";
import { chinaTime, chinaToday, formatNumber, formatPercent, signed } from "../../utils/format";
import { gap, t } from "../../i18n";
import { DataTable, type Column } from "../workbench/DataTable";
import { Command, Fact } from "../workbench/parts";
import { BY_HAND, DIVIDENDS_COMMAND, SNAPSHOT_COMMAND, evidenceDue, evidenceLine } from "./accountState";
import { paid, paidKinds } from "./costs";
import { Notice, orderWords } from "./OrderForm";

const STATE: Record<PaperSubmission["state"], { label: string; tone?: "success" | "warning" | "danger" }> = {
  waiting: { label: t("等待成交") }, filled: { label: t("已成交"), tone: "success" }, partly_filled: { label: t("部分成交"), tone: "warning" },
  not_filled: { label: t("没有成交"), tone: "warning" }, refused: { label: t("被拒绝"), tone: "danger" }, cancelled: { label: t("已撤回") },
  interrupted: { label: t("处理中断"), tone: "danger" },
};

/** When a waiting order comes to its end, and whether it can still be taken back. `byHand`: stocks are held and no schedule takes the
 *  closing snapshots, without which the account does not get to that session. */
function waitLine({ session, sessionOver, resultOn, cancellable }: PaperSubmission, byHand: boolean): string | null {
  if (!resultOn) return null;
  if (sessionOver && chinaToday() > resultOn) return t("{0} 已收盘，不能再撤回。本该在 {1} 中午入账，还没有：当天的行情没有到，或者账户停在更早的一天。", session, resultOn);
  return [
    sessionOver ? t("{0} 已收盘，不能再撤回。当天行情到达后入账，一般在 {1} 中午（北京时间 12 点，日本时间 13 点左右）。", session, resultOn)
      : [cancellable ? "" : t("收盘集合竞价已经开始，不能再撤回。"), t("结果在 {0} 中午前后（北京时间）能看到。", resultOn)].filter(Boolean).join(gap),
    byHand ? t("前提是 {0} 的收盘快照当晚手工采好了。", session) : "",
  ].filter(Boolean).join(gap);
}

function Outcome({ row, byHand = false, children }: { row: PaperSubmission; byHand?: boolean; children?: ReactNode }): JSX.Element {
  const wait = waitLine(row, byHand);
  return (
    <span className="paper-outcome">
      <span className="atlas-chip" data-tone={row.expected && refuses(row.expected) ? "warning" : STATE[row.state].tone}>{row.sessionOver ? t("等待入账") : STATE[row.state].label}</span>
      {children}
      {row.expected?.length ? <small>{standsAgainst(row.expected)}</small> : !row.expected ? <small>{t("要用的数据现在读不出来，不知道会不会被拒绝。")}</small> : null}
      {wait ? <small>{wait}</small> : null}
      {row.fill ? <small>{t("{0} 股，每股 {1} 元，已含滑点；其中滑点整笔合计 {2} 元", formatNumber(row.filledQuantity, 0), formatNumber(row.fill.price, 3), formatNumber(row.fill.costs.slippage))}</small> : null}
      {row.fill ? <small>{t("另付费用 {0}：{1}", formatNumber(paid(row.fill.costs)), paidKinds(row.fill.costs))}</small> : null}
      {row.why ? <small>{row.why.text}</small> : null}
    </span>
  );
}

const rowKey = (row: PaperSubmission): string => `${row.runId}/${row.idempotencyKey}`;
const enteredAt = (row: PaperSubmission): string => `${row.symbol} · ${chinaTime(row.enteredAt) ?? t("时间未记录")}`;
const WHAT: Array<Column<PaperSubmission>> = [
  { header: t("证券"), cell: (row) => row.name ?? row.symbol },
  { header: t("委托"), cell: (row) => <><span className="paper-line">{row.side === "BUY" ? t("买入 {0} 股", formatNumber(row.quantity, 0)) : t("卖出 {0} 股", formatNumber(row.quantity, 0))}</span>{" "}<small>{row.limitPrice ? t("限价 {0}", formatNumber(row.limitPrice)) : t("按收盘价")}</small></> },
  { header: t("委托日期"), short: true, minor: true, cell: (row) => row.session },
];

/** What still waits, with what stands against it; and the answer to a cancellation, whose row moves on to the finished ones. */
export function WaitingOrders({ byHand }: { byHand: boolean }): JSX.Element {
  const queryClient = useQueryClient();
  const query = usePaperSubmissions();
  const [answer, busy] = [useRef<HTMLParagraphElement>(null), useRef(false)];
  const cancel = useMutation({
    mutationFn: cancelPaperOrder,
    onSettled: () => {
      busy.current = false;
      void queryClient.invalidateQueries({ queryKey: PAPER_SUBMISSIONS_QUERY_KEY });
      void queryClient.invalidateQueries({ queryKey: PAPER_ACCOUNT_QUERY_KEY });
    },
  });
  useEffect(() => { if (cancel.data || cancel.error) answer.current?.focus(); }, [cancel.data, cancel.error]);
  const take = (row: PaperSubmission): void => {
    if (busy.current) return;
    busy.current = true;
    cancel.mutate(row);
  };
  const rows = query.isError ? undefined : query.data?.data.filter((row) => row.state === "waiting");
  return (
    <section className="atlas-surface" aria-labelledby="paper-waiting-title">
      <header className="atlas-surface-header"><h2 id="paper-waiting-title">{t("等待中的委托")}</h2><small>{t("提交时间为北京时间")}</small></header>
      {cancel.error ? <Notice tone="danger" latest={answer}>{unanswered(cancel.error) ? t("没有收到服务的回答，不知道撤回了没有。看这笔委托是不是还在等待，需要的话再撤一次。") : t("没有撤回：{0}。", inWords(cancel.error))}</Notice>
        : cancel.data && cancel.variables ? <Notice tone="success" latest={answer}>{t("已撤回：{0}，委托日期 {1}。", orderWords(cancel.variables), cancel.variables.session)}</Notice> : null}
      {!rows ? <StateView state={query.isPending ? "loading" : "error"} title={query.isPending ? undefined : t("读不到委托")} detail={query.error?.message ?? t("正在读取委托。")} />
        : !rows.length ? <div className="atlas-surface-body"><p>{t("没有等待中的委托。")}</p></div>
          : <DataTable label={t("等待中的委托")} rows={rows} rowKey={rowKey} note={enteredAt} columns={[...WHAT, {
            header: t("状态"), cell: (row) => (
              <Outcome row={row} byHand={byHand}>{row.cancellable ? <button type="button" className="atlas-action" disabled={cancel.isPending} aria-label={t("撤回：{0}，委托日期 {1}", orderWords(row), row.session)} onClick={() => take(row)}>{t("撤回")}</button> : null}</Outcome>),
          }]} />}
    </section>
  );
}

const PAGE = 20;

/** Every order that has come to an end, the newest first. */
export function DoneOrders(): JSX.Element | null {
  const query = usePaperSubmissions();
  const [shown, setShown] = useState(PAGE);
  const rows = query.isError ? [] : query.data?.data.filter((row) => row.state !== "waiting") ?? [];
  return !rows.length ? null : (
    <section className="atlas-surface" aria-labelledby="paper-done-title">
      <header className="atlas-surface-header"><h2 id="paper-done-title">{t("已结束的委托")}</h2><small>{t("元，提交时间为北京时间")}</small></header>
      <DataTable label={t("已结束的委托")} rows={rows.slice(0, shown)} rowKey={rowKey} note={enteredAt} columns={[...WHAT,
        { header: t("结果"), cell: (row) => <Outcome row={row} /> },
        { header: t("现金变化"), numeric: true, cell: (row) => (row.fill ? signed(row.fill.cash) : "") }]} />
      {rows.length > shown ? <div className="atlas-surface-body"><button type="button" className="atlas-action" onClick={() => setShown(shown + PAGE)}>{t("再显示 {0} 笔，还有 {1} 笔", Math.min(PAGE, rows.length - shown), rows.length - shown)}</button></div> : null}
    </section>
  );
}

/** Whether the last session that ended can be booked, what follows if not, and the two commands that see to it. */
function TonightsData({ account }: { account: PaperAccount }): JSX.Element {
  const { holdings, shell, progress: { blocked, evidence, closedSession, snapshotByHand } } = account;
  const { session, booked, snapshot, exDatesKnown, unread = [], today } = evidence ?? {};
  const due = evidenceDue(account);
  const names = unread.map((symbol) => stockWords({ symbol, name: holdings.find((row) => row.symbol === symbol)?.name ?? null })).join(t("、"));
  return (
    <>
      <p><strong>{due?.tone ? t("需要处理：{0}。", due.words) : due && snapshotByHand ? t("{0}。", due.words) : t("现在没有要做的。")}</strong>{gap}{evidenceLine(account)}</p>
      <p>{t("分红和送转在除权除息日入账，这需要当天收盘后更新两份数据；做完之前，账户停在前一天。")}</p>
      {evidence ? (
        <dl className="atlas-facts">
          <Fact label={t("收盘快照")}>{snapshot ? t("{0} 的已保存", session) : today ? t("{0} 的还没有采", session) : t("{0} 的错过了", session)}<small>{snapshot || booked ? null : today ? t("北京时间 24 点（日本时间次日 1 点）之前还能采。错过了，账户就停在 {0}，直到重新取得全市场的复权因子。", closedSession)
            : t("不能补采。账户停在 {0}，直到重新取得全市场的复权因子。", closedSession)}</small></Fact>
          <Fact label={t("分红检查")}>{booked ? t("{0} 已入账，不用再查", session) : names ? t("还没有读：{0}", names) : exDatesKnown ? t("{0} 的已完成，没有要读的", session) : t("{0} 还不知道", session)}
            <small>{booked || exDatesKnown ? null : names ? t("它们那天除权除息。读过之前，账户停在 {0}。", closedSession) : t("先要有前面各个交易日的数据和当天的快照，才知道哪只股票除权除息。")}</small></Fact>
        </dl>
      ) : null}
      {snapshotByHand && !blocked ? <p><Link className="ops-link" to={`#${BY_HAND}`}>{t("看要运行的命令")}</Link></p> : (
        <details key={due?.tone} open={Boolean(due?.tone)}>
          <summary>{t("要运行的命令")}</summary>
          <ol>
            <li>{t("收盘后、北京时间 24 点（日本时间次日 1 点）之前：")}<Command>{`${shell} ${SNAPSHOT_COMMAND}`}</Command></li>
            <li>{t("接着运行下面这条。多数日子没有要读的，它会马上结束：")}<Command>{`${shell} ${DIVIDENDS_COMMAND}`}</Command></li>
          </ol>
        </details>
      )}
    </>
  );
}

const direction = (value: number): "up" | "down" | undefined => (value > 0 ? "up" : value < 0 ? "down" : undefined);

/** A holding whose trading has ended: what becomes of it, and whether there is anything to do. */
function delistedText(row: PaperHolding): string {
  return row.writeOffDue ? t("{0} 已于 {1} 退市，下一个交易日按 0 核销。", stockWords(row), row.delisted)
    : t("{0} 已于 {1} 退市，没有退市整理期的公告。持有人得到了什么（换股、现金，还是转到退市板块）本机没有记录，所以不核销，一直按最后收盘价计值，可能偏高。它不影响其他委托，你在这里没有要做的事。", stockWords(row), row.delisted);
}

export function Holdings({ account }: { account: PaperAccount }): JSX.Element {
  const { holdings, progress } = account;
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
        <TonightsData account={account} />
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
      <div className="atlas-surface-body"><p>{t("已实现盈亏包含税前的分红，红利税在卖出时扣。退市整理期结束时还持有的股票一律按 0 计，与回测的规则相同。")}</p></div>
    </section>
  );
}
