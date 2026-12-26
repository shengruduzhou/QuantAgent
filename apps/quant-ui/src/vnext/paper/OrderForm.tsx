import { useEffect, useRef, useState, type ReactNode, type Ref } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { inWords, refuses, sendPaperOrder, stockWords, unanswered, type PaperOrderDraft, type PaperPreview, type PaperProgress, type PaperReason, type PaperSide, type PaperSubmission } from "../../api/paperAccount";
import { useApi } from "../../hooks/useApi";
import { PAPER_ACCOUNT_QUERY_KEY, PAPER_SUBMISSIONS_QUERY_KEY, usePaperSubmissions } from "../../hooks/usePaperAccount";
import { formatNumber } from "../../utils/format";
import { newId } from "../../utils/id";
import { gap, t, tx } from "../../i18n";
import { StockSearch } from "../market/StockSearch";
import { Field, SelectField } from "../workbench/fields";
import { Fact } from "../workbench/parts";
import { costRules, paid, paidKinds } from "./costs";

/** What is typed, as it is typed. The key belongs to it: sent again unchanged it is the same order, changed it is another. */
interface Draft { key: string; symbol: string; side: PaperSide; shares: string; limit: string }
/** An order as it was sent. ``failed``: when its answer did not come, and nobody here knew whether it had arrived.
 *  Sent again just so, key and day included, it stays one order. */
interface Sent { order: PaperOrderDraft; words: string; failed: number }
const EMPTY = (): Draft => ({ key: newId("order"), symbol: "", side: "BUY", shares: "", limit: "" });
const MOST_SHARES = 100_000_000;
const PREVIEW_QUERY_KEY = ["paper-preview"] as const;
/** The preview waits this long after the last key. */
const PAUSE = 400;

/** The number somebody typed, or null. Commas stand between thousands only: "43,5" is no price. */
export function typedNumber(text: string): number | null {
  const plain = text.normalize("NFKC").trim();
  if (!/^(\d+|\d{1,3}(,\d{3})+)?(\.\d*)?$/.test(plain)) return null;
  const value = Number(plain.replace(/,/g, ""));
  return value > 0 ? value : null;
}
const typedShares = (text: string): number | null => {
  const value = typedNumber(text);
  return value !== null && Number.isInteger(value) && value <= MOST_SHARES ? value : null;
};
const sameOrder = (draft: Draft, order: Pick<PaperOrderDraft, "symbol" | "side" | "quantity" | "limitPrice">): boolean =>
  draft.symbol === order.symbol && draft.side === order.side && typedShares(draft.shares) === order.quantity && typedNumber(draft.limit) === order.limitPrice;

export const orderWords = (order: Pick<PaperSubmission, "side" | "quantity" | "symbol" | "name">): string =>
  (order.side === "BUY" ? t("买入 {0} 股 {1}", formatNumber(order.quantity, 0), stockWords(order)) : t("卖出 {0} 股 {1}", formatNumber(order.quantity, 0), stockWords(order)));

/** A number as it is typed. Enter takes it over and sends nothing: the field belongs to no form that could be sent. */
function Entry({ label, hint, wrong, value, whole, input, onType, onDone }: {
  label: string; hint: string; wrong: string | null; value: string; whole?: boolean; input?: Ref<HTMLInputElement>; onType: (text: string) => void; onDone: () => void;
}): JSX.Element {
  return (
    <Field label={label} hint={hint} wrong={wrong}>
      {(control) => <input {...control} ref={input} value={value} inputMode={whole ? "numeric" : "decimal"} autoComplete="off"
        onChange={(event) => onType(event.target.value)} onBlur={onDone} onKeyDown={(event) => { if (event.key === "Enter") onDone(); }} />}
    </Field>
  );
}

/** What became of a press of a button. The latest one takes the focus. */
export function Notice({ tone, latest, children }: { tone: "success" | "warning" | "danger"; latest?: Ref<HTMLDivElement>; children: ReactNode }): JSX.Element {
  return <div ref={latest} tabIndex={-1} role={tone === "danger" ? "alert" : "status"} className="paper-notice" data-tone={tone}>{children}</div>;
}

/** What stands against an order: one reason in a sentence, several with a line each. */
export function Against({ reasons, lead = t("按最近的收盘价会被拒绝") }: { reasons: PaperReason[]; lead?: string }): JSX.Element | null {
  if (reasons.length < 2) return reasons.length ? <>{refuses(reasons) ? t("{0}：{1}。", lead, reasons[0].text) : t("{0}。", reasons[0].text)}</> : null;
  return <>{t("{0}：", lead)}<ul className="reason-list">{reasons.map(({ code, text }) => <li key={code}>{text}</li>)}</ul></>;
}

/** What would keep the order from filling; nothing where nothing would. */
function Verdict({ preview: { refusals, sendable, most, last } }: { preview: PaperPreview }): JSX.Element | null {
  if (!refuses(refusals)) return refusals.length ? <>{t("{0}。当天仍然这样就不成交。", refusals[0].text)}</> : null;
  return (
    <>
      <Against reasons={refusals} lead={!sendable ? t("不能提交") : last ? t("按 {0} 的收盘价估计，这笔委托会被拒绝", last.date) : t("这笔委托会被拒绝")} />
      {most === null ? null : gap}{most === null ? null : most ? t("最多能买 {0} 股。", formatNumber(most, 0)) : t("现在一手也买不了。")}
    </>
  );
}

/** What the order would cost at the last close. The price of its own session is not known to anyone yet. */
function Estimate({ preview: { last, estimate, session, sendable, quantity, side, held, sellable } }: { preview: PaperPreview }): JSX.Element {
  return (
    <dl className="atlas-facts paper-estimate">
      {sendable ? <Fact label={t("委托日期")}>{session}<small>{t("当天北京时间 14:57（日本时间 15:57）之前可以撤回")}</small></Fact> : null}
      {side === "SELL" ? <Fact label={t("现在持有")}>{t("{0} 股", formatNumber(held, 0))}<small>{t("其中可卖 {0} 股", formatNumber(sellable, 0))}</small></Fact> : null}
      {last ? <Fact label={t("最近的收盘价")}>{t("{0} 元", formatNumber(last.close))}<small>{last.snapshot ? tx("{0} 的收盘快照，估计和检查都按它", <time>{last.date}</time>) : tx("{0} 的日行情，估计和检查都按它", <time>{last.date}</time>)}</small></Fact> : null}
      {estimate ? <>
        <Fact label={t("估计成交价")}>{t("{0} 元", formatNumber(estimate.price, 3))}<small>{t("已含滑点，其中滑点整笔合计 {0} 元，不再另扣", formatNumber(estimate.costs.slippage))}</small></Fact>
        <Fact label={t("估计成交金额")}>{t("{0} 元", formatNumber(estimate.notional))}{last && estimate.quantity < quantity ? <small>{t("按 {0} 的成交量，只能成交 {1} 股", last.date, formatNumber(estimate.quantity, 0))}</small> : null}</Fact>
        <Fact label={t("另付的费用")}>{t("{0} 元", formatNumber(paid(estimate.costs)))}<small>{t("从现金里扣：{0}", paidKinds(estimate.costs))}</small></Fact>
        <Fact label={t("成交后的现金")}>{t("{0} 元", formatNumber(estimate.cashAfter))}{estimate.others ? <small>{estimate.cashAfterAll < 0
          ? t("等待中的另外 {0} 笔也成交的话，现金不够，差 {1} 元", estimate.others, formatNumber(-estimate.cashAfterAll)) : t("等待中的另外 {0} 笔也成交的话，剩 {1} 元", estimate.others, formatNumber(estimate.cashAfterAll))}</small> : null}</Fact>
      </> : null}
    </dl>
  );
}

/** One order for the next session. Only a button sends it, and only once its estimate is on the page. */
export function OrderForm({ progress, writable, without }: { progress: PaperProgress; writable: boolean; without: string[] | undefined }): JSX.Element {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState(EMPTY);
  const [done, setDone] = useState(draft.key);
  const [searching, setSearching] = useState(false); // another stock is named above than the one that was chosen
  const [lost, setLost] = useState<Sent[]>([]); // sent and not answered; each stands below until it is known what became of it
  const [shares, result, sending] = [useRef<HTMLInputElement>(null), useRef<HTMLDivElement>(null), useRef(false)];
  const list = usePaperSubmissions();
  const rowOf = ({ order }: Sent): PaperSubmission | undefined => list.data?.data.find((row) => row.idempotencyKey === order.key);
  const { key, symbol, side } = draft;
  useEffect(() => {
    const pause = window.setTimeout(() => setDone(key), PAUSE);
    return () => window.clearTimeout(pause);
  }, [key]);

  const [quantity, limitPrice] = [typedShares(draft.shares), typedNumber(draft.limit)];
  const wrongShares = Boolean(draft.shares.trim()) && quantity === null;
  const wrongLimit = Boolean(draft.limit.trim()) && limitPrice === null;
  const settled = done === key; // half a number is neither estimated nor called wrong
  const ready = settled && !searching && symbol !== "" && quantity !== null && !wrongLimit;
  const query = useApi<PaperPreview>(PREVIEW_QUERY_KEY, ready ? "/paper/orders/preview" : null, { symbol, side, quantity, limitPrice }, { staleTime: 5_000, refetchInterval: 30_000 });
  const preview = ready && !query.isError ? query.data?.data : undefined;

  const send = useMutation({
    mutationFn: ({ order }: Sent) => sendPaperOrder(order),
    onSuccess: (_, { order }) => setDraft((last) => (last.key === order.key ? EMPTY() : last)), // the next one may be typed by now
    onSettled: (_, error, sent) => {
      sending.current = false;
      const silent = Boolean(error && unanswered(error));
      setLost((last) => [...last.filter(({ order }) => order.key !== sent.order.key), ...(silent ? [{ ...sent, failed: Date.now() }] : [])]);
      if (silent) setDraft((last) => (sameOrder(last, sent.order) ? { ...last, key: sent.order.key } : last)); // changed and changed back meanwhile: still that order
      for (const queryKey of [PAPER_ACCOUNT_QUERY_KEY, PAPER_SUBMISSIONS_QUERY_KEY, PREVIEW_QUERY_KEY]) void queryClient.invalidateQueries({ queryKey });
    },
  });
  useEffect(() => { if (send.data || send.error) result.current?.focus(); }, [send.data, send.error]);
  const submit = (sent: Sent): void => {
    if (sending.current) return;
    sending.current = true; // two clicks in one moment come before the button is drawn as disabled
    send.mutate(sent);
  };
  const unknown = (sent: Sent): boolean => !rowOf(sent) && list.dataUpdatedAt < sent.failed; // no list read since then shows it or leaves it out
  const change = (part: Partial<Draft>): void => {
    if (!send.isPending) send.reset();
    setLost((last) => last.filter(unknown));
    setDraft((last) => {
      const next = { ...last, ...part };
      return { ...next, key: lost.find((sent) => unknown(sent) && sameOrder(next, sent.order))?.order.key ?? newId("order") };
    });
  };
  const arrived = lost.some((sent) => sent.order.key === key && rowOf(sent)); // the answer was lost, the order was not
  useEffect(() => { if (arrived) setDraft(EMPTY()); }, [arrived]);

  const refused = Boolean(preview && refuses(preview.refusals));
  const twin = Boolean(preview && list.data?.data.some((row) => row.state === "waiting" && row.session === preview.session && row.idempotencyKey !== key && sameOrder(draft, row)));
  const twice = t("已经有一笔同样的委托在等待。再提交就是第二笔，两笔都会执行。");
  const wrong: [string | null, string | null] = [
    settled && wrongShares ? t("股数要填大于 0 的整数。委托没有提交。") : null, settled && wrongLimit ? t("限价要填大于 0 的数字。委托没有提交。") : null];
  const judged = !preview || refused ? "" : preview.estimate
    ? t("估计好了：成交价 {0} 元，另付费用 {1} 元，成交后的现金 {2} 元。", formatNumber(preview.estimate.price, 3), formatNumber(paid(preview.estimate.costs)), formatNumber(preview.estimate.cashAfter)) : "";
  const outcomes = [...(send.data && send.variables ? [{ ...send.variables, failed: 0 }] : []), ...lost];
  return (
    <section className="atlas-surface" aria-labelledby="paper-form-title">
      <header className="atlas-surface-header"><h2 id="paper-form-title">{t("下一笔纸面委托")}</h2><small>{progress.nextSession ? t("委托日期 {0}", progress.nextSession) : t("委托日期未知")}</small></header>
      <div className="atlas-surface-body paper-form">
        <StockSearch symbol={symbol} onType={(text) => setSearching(text.trim().toUpperCase() !== symbol)} onPick={(picked) => { setSearching(false); change({ symbol: picked }); shares.current?.focus(); }} />
        <div className="atlas-form">
          <SelectField label={t("买卖")} value={side} options={[["BUY", t("买入")], ["SELL", t("卖出")]]} onChange={(next) => change({ side: next })} />
          <Entry label={t("股数")} hint={side === "BUY" ? t("按 100 股一手") : t("按 100 股一手，零股只能随全部持仓一次卖出")} wrong={wrong[0]} value={draft.shares} whole input={shares} onType={(text) => change({ shares: text })} onDone={() => setDone(key)} />
          <Entry label={t("限价（元）")} hint={t("可以不填。成交价含滑点，也不能越过它")} wrong={wrong[1]} value={draft.limit} onType={(text) => change({ limit: text })} onDone={() => setDone(key)} />
        </div>
        <div className="sr-only" role="status">{wrong[0] ?? wrong[1] ?? <>{judged}{gap}{preview ? <Verdict preview={preview} /> : null}{gap}{twin ? twice : null}</>}</div>
        {!symbol || searching || !draft.shares.trim() ? <p>{t("选好股票、填好股数，这里会先列出价格和成本。")}</p>
          : wrongShares || wrongLimit ? null
            : ready && query.error ? <p className="paper-notice" data-tone="danger" role="alert">{inWords(query.error)} <button type="button" className="atlas-action" onClick={() => void query.refetch()}>{t("重新估算")}</button></p>
              : preview ? <h3>{preview.name ?? preview.symbol} <small>{preview.symbol}{preview.industry ? ` · ${preview.industry}` : ""}</small></h3> : <p>{t("正在估算。")}</p>}
        {preview ? <Estimate preview={preview} /> : null}
        {preview?.announced && preview.last ? <p className="paper-notice" data-tone="warning">{t("那天除权除息，公告为每股现金 {0} 元、送转 {1} 股，参考价会变，限价可能因此被拒绝。这里的估计和检查仍按 {2} 的收盘价。", formatNumber(preview.announced.cash, 3), formatNumber(preview.announced.newShares, 3), preview.last.date)}</p> : null}
        {preview?.refusals.length ? <div className="paper-notice" data-tone={preview.sendable ? "warning" : "danger"}><Verdict preview={preview} /></div> : null}
        {twin ? <p className="paper-notice" data-tone="warning">{twice}</p> : null}
        <button type="button" className="atlas-action" data-variant={preview?.sendable && (refused || twin) ? undefined : "primary"} disabled={!writable || !preview?.sendable || send.isPending} onClick={() => {
          if (!preview?.sendable || quantity === null) return;
          const order = { symbol, side, quantity, limitPrice };
          submit(lost.find((sent) => sent.order.key === key) ?? { order: { ...order, key, tradeDate: preview.session }, words: orderWords({ ...order, name: preview.name }), failed: 0 });
        }}>
          {send.isPending ? t("正在提交") : refused && preview?.sendable ? t("仍然提交（预计会被拒绝）") : twin ? t("再提交一笔同样的委托") : side === "BUY" ? t("提交买入委托") : t("提交卖出委托")}
        </button>
        {send.error && !unanswered(send.error) ? <Notice tone="danger" latest={result}>{t("没有提交：{0}。", inWords(send.error))}</Notice> : null}
        {outcomes.map((sent) => {
          const { words, failed, order: { key: id, tradeDate } } = sent;
          const row = rowOf(sent);
          const latest = id === send.variables?.order.key ? result : undefined;
          if (row && row.state !== "waiting") return null;
          if (row || !failed) {
            const against = row?.expected ?? [];
            return (
              <Notice key={id} tone={refuses(against) ? "warning" : "success"} latest={latest}>
                {t("已提交：{0}，委托日期 {1}。在下面等待中的委托里可以撤回。", words, tradeDate)}{gap}<Against reasons={against} />
              </Notice>);
          }
          return (
            <Notice key={id} tone="danger" latest={latest}>
              {unknown(sent) ? t("没有收到服务的回答，不知道收到了这笔委托没有：{0}，委托日期 {1}。再提交这一笔也不会重复下单。", words, tradeDate)
                : t("服务没有回答，等待中的委托里也没有这一笔：{0}，委托日期 {1}。再提交这一笔不会重复下单。", words, tradeDate)}{" "}
              <button type="button" className="atlas-action" disabled={!writable || send.isPending} onClick={() => submit(sent)}>{t("再提交这一笔")}</button>
            </Notice>);
        })}
        <details>
          <summary>{t("成交、费用和记账的约定")}</summary>
          <ul>
            <li>{t("委托日期当天北京时间 9:15（日本时间 10:15）之前提交的算当天，之后的算下一个交易日。没有真实价格就不成交。")}</li>
            <li>{progress.stocksQuiet ? t("能下单的股票有 {0} 只，其中 {1} 只在 {2} 没有成交。", formatNumber(progress.stocks, 0), progress.stocksQuiet, progress.panelSession) : t("能下单的股票有 {0} 只。", formatNumber(progress.stocks, 0))}{gap}{without?.length ? t("还不能下单：{0}。它们的日行情还没有通过验收。", without.join(t("、"))) : null}</li>
            <li>{t("按当天收盘价成交，每笔最多成交当天成交量的十分之一；部分买入时可能带零股。")}</li>
            <li>{t("估计用最近的收盘价：日行情还没有那一天时，取当晚的收盘快照。成交、估值和委托当天的检查只按日行情。")}</li>
            <li>{t("同一天的委托按提交的先后处理：先提交的买入用不到后提交的卖出换来的现金。")}</li>
            <li>{t("检查上限和现金时只看账户现在的样子。其他等待中的委托先成交的话，这笔可能因此被拒绝。")}</li>
            {costRules(progress.costRates).map((rule) => <li key={rule}>{rule}</li>)}
            <li>{t("填了限价，单笔金额、现金和占净值的上限都按限价算。")}</li>
            <li>{t("送转的新股在除权日当天就能卖，回测要等到下一个交易日。连零股一起卖出全部持仓时，如果当天多出新股，这笔委托会被拒绝，要按新的股数再提交。")}</li>
            <li>{t("现金没有利息。这个账户没有对照的基准。")}</li>
          </ul>
        </details>
      </div>
    </section>
  );
}
