import { useEffect, useRef, useState, type ReactNode, type Ref } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { inWords, sendPaperOrder, unanswered, type PaperOrderDraft, type PaperPreview, type PaperProgress, type PaperSide } from "../../api/paperAccount";
import { useApi } from "../../hooks/useApi";
import { PAPER_ACCOUNT_QUERY_KEY, PAPER_SUBMISSIONS_QUERY_KEY, usePaperSubmissions } from "../../hooks/usePaperAccount";
import { formatNumber } from "../../utils/format";
import { newId } from "../../utils/id";
import { gap, t } from "../../i18n";
import { StockSearch } from "../market/StockSearch";
import { Field, SelectField } from "../workbench/fields";
import { Fact } from "../workbench/parts";
import { costRules, paid, paidKinds } from "./costs";

/** What is typed, as it is typed. The key belongs to it: sent again unchanged it is the same order, changed it is another. */
interface Draft { key: string; symbol: string; side: PaperSide; shares: string; limit: string }
const EMPTY = (): Draft => ({ key: newId("order"), symbol: "", side: "BUY", shares: "", limit: "" });
const MOST_SHARES = 100_000_000;
/** The preview waits this long after the last key. */
const PAUSE = 400;

/** The number somebody typed, or null. Commas stand between thousands only: "43,5" is no price. */
export function typedNumber(text: string): number | null {
  const plain = text.normalize("NFKC").trim();
  if (!/^(\d+|\d{1,3}(,\d{3})+)?(\.\d*)?$/.test(plain)) return null;
  const value = Number(plain.replace(/,/g, ""));
  return value > 0 ? value : null;
}

export const orderWords = (side: PaperSide, quantity: number, stock: string): string =>
  (side === "BUY" ? t("买入 {0} 股 {1}", formatNumber(quantity, 0), stock) : t("卖出 {0} 股 {1}", formatNumber(quantity, 0), stock));

/** A number as it is typed. Enter takes it over and sends nothing: the field belongs to no form that could be sent. */
function Entry({ label, hint, wrong, value, whole, input, onType, onDone }: {
  label: string; hint: string; wrong: string | null; value: string; whole?: boolean; input?: Ref<HTMLInputElement>; onType: (text: string) => void; onDone: () => void;
}): JSX.Element {
  return (
    <Field label={label} hint={wrong ? <span className="paper-wrong">{wrong}</span> : hint}>
      {(control) => <input {...control} ref={input} value={value} inputMode={whole ? "numeric" : "decimal"} autoComplete="off" aria-invalid={wrong ? true : undefined}
        onChange={(event) => onType(event.target.value)} onBlur={onDone} onKeyDown={(event) => { if (event.key === "Enter") onDone(); }} />}
    </Field>
  );
}

const refusedText = ({ refusals, sendable }: PaperPreview): string => {
  const why = refusals.map(({ text }) => text).join(t("；"));
  return sendable ? t("按最近的收盘价，这笔委托会被拒绝：{0}。没有计入其他等待中的委托。", why) : t("不能提交：{0}。", why);
};
const missesLimit = ({ estimate, limitPrice, side }: PaperPreview): boolean =>
  Boolean(limitPrice && estimate && (side === "BUY" ? estimate.price > limitPrice : estimate.price < limitPrice));

/** What the order would cost at the last close. The price of its own session is not known to anyone yet. */
function Estimate({ preview: { last, estimate, session, refusals, quantity, side, held, sellable } }: { preview: PaperPreview }): JSX.Element {
  return (
    <dl className="atlas-facts" data-columns="2">
      <Fact label={t("委托日期")}>{session}<small>{t("能成交的话，按当天收盘价成交。当天北京时间 14:57（日本时间 15:57）之前可以撤回")}</small></Fact>
      {side === "SELL" ? <Fact label={t("现在持有")}>{t("{0} 股", formatNumber(held, 0))}<small>{t("其中可卖 {0} 股", formatNumber(sellable, 0))}</small></Fact> : null}
      {last ? <Fact label={t("最近收盘价")}>{t("{0} 元", formatNumber(last.close))}<small>{last.date}</small></Fact> : null}
      {estimate ? <>
        <Fact label={t("估计成交价")}>{t("{0} 元", formatNumber(estimate.price, 3))}<small>{t("滑点 {0} 元已经算在里面，不再另扣", formatNumber(estimate.costs.slippage))}</small></Fact>
        <Fact label={t("估计成交金额")}>{t("{0} 元", formatNumber(estimate.notional))}{estimate.quantity < quantity ? <small>{t("按最近一天的成交量，只能成交 {0} 股", formatNumber(estimate.quantity, 0))}</small> : null}</Fact>
        <Fact label={t("另付的费用")}>{t("{0} 元", formatNumber(paid(estimate.costs)))}<small>{t("从现金里扣：{0}", paidKinds(estimate.costs))}</small></Fact>
        {refusals.length ? null : <Fact label={t("成交后的现金")}>{t("{0} 元", formatNumber(estimate.cashAfter))}<small>{t("没有计入其他等待中的委托")}</small></Fact>}
      </> : null}
    </dl>
  );
}

/** One order for the next session. Only the button sends it, and only once its estimate is on the page. */
export function OrderForm({ progress, writable, without }: { progress: PaperProgress; writable: boolean; without: string[] | undefined }): JSX.Element {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState(EMPTY);
  const [done, setDone] = useState(draft.key);
  const [searching, setSearching] = useState(false); // another stock is named above than the one that was chosen
  const [shares, result, sending] = [useRef<HTMLInputElement>(null), useRef<HTMLParagraphElement>(null), useRef(false)];
  const rows = usePaperSubmissions().data?.data;
  const { key, symbol, side } = draft;
  useEffect(() => {
    const pause = window.setTimeout(() => setDone(key), PAUSE);
    return () => window.clearTimeout(pause);
  }, [key]);

  const typed = typedNumber(draft.shares);
  const quantity = typed !== null && Number.isInteger(typed) && typed <= MOST_SHARES ? typed : null;
  const limitPrice = typedNumber(draft.limit);
  const wrongShares = Boolean(draft.shares.trim()) && quantity === null;
  const wrongLimit = Boolean(draft.limit.trim()) && limitPrice === null;
  const settled = done === key; // half a number is neither estimated nor called wrong
  const ready = settled && !searching && symbol !== "" && quantity !== null && !wrongLimit;
  const query = useApi<PaperPreview>(["paper-preview"], ready ? "/paper/orders/preview" : null, { symbol, side, quantity, limitPrice }, { staleTime: 5_000, refetchInterval: 30_000 });
  const preview = ready && !query.isError ? query.data?.data : undefined;

  const send = useMutation({
    mutationFn: ({ order }: { order: PaperOrderDraft; words: string }) => sendPaperOrder(order),
    onSuccess: () => setDraft(EMPTY()),
    onSettled: () => {
      sending.current = false;
      void queryClient.invalidateQueries({ queryKey: PAPER_ACCOUNT_QUERY_KEY });
      void queryClient.invalidateQueries({ queryKey: PAPER_SUBMISSIONS_QUERY_KEY });
    },
  });
  useEffect(() => { if (send.data || send.error) result.current?.focus(); }, [send.data, send.error]);
  const submit = (): void => {
    if (sending.current || !preview?.sendable || quantity === null) return;
    sending.current = true; // two clicks in one moment come before the button is drawn as disabled
    send.mutate({ order: { key, symbol, side, quantity, limitPrice }, words: orderWords(side, quantity, preview.name ?? symbol) });
  };
  const change = (part: Partial<Draft>): void => {
    if (!send.isPending) send.reset();
    setDraft((last) => ({ ...last, ...part, key: newId("order") }));
  };
  const sent = rows?.find((row) => row.idempotencyKey === send.variables?.order.key);
  const arrived = Boolean(send.error && sent); // the answer was lost, the order was not
  useEffect(() => { if (arrived) setDraft(EMPTY()); }, [arrived]);
  const session = send.data?.data.request.tradeDate ?? sent?.session;
  const refused = Boolean(preview?.refusals.length);
  const facts = preview ? <Estimate preview={preview} /> : null;
  const wrong: [string | null, string | null] = [
    settled && wrongShares ? t("股数要填大于 0 的整数。委托没有提交。") : null, settled && wrongLimit ? t("限价要填大于 0 的数字。委托没有提交。") : null];
  const spoken = wrong[0] ?? wrong[1] ?? (!preview ? "" : refused ? refusedText(preview) : preview.estimate
    ? t("估计好了：成交价 {0} 元，另付费用 {1} 元，成交后的现金 {2} 元。", formatNumber(preview.estimate.price, 3), formatNumber(paid(preview.estimate.costs)), formatNumber(preview.estimate.cashAfter)) : "");
  let outcome: ReactNode = null;
  if (send.error && !sent) {
    outcome = <p ref={result} tabIndex={-1} role="alert" className="paper-notice" data-tone="danger">{unanswered(send.error)
      ? t("没有收到服务的回答。这笔委托可能已经收到，也可能没有：看下面等待中的委托。那里没有的话，不要改动，再提交一次，不会重复下单。") : t("没有提交：{0}。", inWords(send.error))}</p>;
  } else if (send.variables && session && (!sent || sent.state === "waiting")) {
    outcome = <p ref={result} tabIndex={-1} role="status" className="paper-notice" data-tone="success">{t("已提交：{0}，委托日期 {1}。在下面等待中的委托里可以撤回。", send.variables.words, session)}</p>;
  }
  return (
    <section className="atlas-surface" aria-labelledby="paper-form-title">
      <header className="atlas-surface-header"><h2 id="paper-form-title">{t("下一笔纸面委托")}</h2><small>{progress.nextSession ? t("委托日期 {0}", progress.nextSession) : t("委托日期未知")}</small></header>
      <div className="atlas-surface-body paper-form">
        <StockSearch symbol={symbol} onType={(text) => setSearching(text.trim().toUpperCase() !== symbol)} onPick={(picked) => { setSearching(false); change({ symbol: picked }); shares.current?.focus(); }} />
        <div className="atlas-form">
          <SelectField label={t("买卖")} value={side} options={[["BUY", t("买入")], ["SELL", t("卖出")]]} onChange={(next) => change({ side: next })} />
          <Entry label={t("股数")} hint={t("买入按 100 股一手")} wrong={wrong[0]} value={draft.shares} whole input={shares} onType={(text) => change({ shares: text })} onDone={() => setDone(key)} />
          <Entry label={t("限价（元）")} hint={t("可以不填。成交价含滑点，也不能越过它")} wrong={wrong[1]} value={draft.limit} onType={(text) => change({ limit: text })} onDone={() => setDone(key)} />
        </div>
        <p className="sr-only" role="status">{spoken}</p>
        {!symbol || searching || !draft.shares.trim() ? <p>{t("选好股票、填好股数，这里会先列出价格和成本。")}</p>
          : wrongShares || wrongLimit ? null
            : ready && query.error ? <p className="paper-notice" data-tone="danger" role="alert">{inWords(query.error)} <button type="button" className="atlas-action" onClick={() => void query.refetch()}>{t("重新估算")}</button></p>
              : preview ? <h3>{preview.name ?? preview.symbol} <small>{preview.symbol}{preview.industry ? ` · ${preview.industry}` : ""}</small></h3> : <p>{t("正在估算。")}</p>}
        {refused ? null : facts}
        {preview?.announced ? <p className="paper-notice" data-tone="warning">{t("那天除权除息，公告为每股现金 {0} 元、送转 {1} 股，参考价会变，限价可能因此被拒绝。这里的估计和检查仍按最近的收盘价。", formatNumber(preview.announced.cash, 3), formatNumber(preview.announced.newShares, 3))}</p> : null}
        {preview && refused ? <p className="paper-notice" data-tone={preview.sendable ? "warning" : "danger"}>{refusedText(preview)}</p>
          : preview && missesLimit(preview) ? <p className="paper-notice" data-tone="warning">{t("按最近的收盘价，估计成交价达不到限价。当天仍达不到就不成交。")}</p> : null}
        <button type="button" className="atlas-action" data-variant={refused && preview?.sendable ? undefined : "primary"} disabled={!writable || !preview?.sendable || send.isPending} onClick={submit}>
          {send.isPending ? t("正在提交") : refused && preview?.sendable ? t("仍然提交（预计会被拒绝）") : side === "BUY" ? t("提交买入委托") : t("提交卖出委托")}
        </button>
        {outcome}
        {refused ? facts : null}
        <details>
          <summary>{t("成交、费用和记账的约定")}</summary>
          <ul>
            <li>{t("委托日期当天北京时间 9:15（日本时间 10:15）之前提交的算当天，之后的算下一个交易日。没有真实价格就不成交。")}</li>
            <li>{progress.stocksQuiet ? t("能下单的股票有 {0} 只，其中 {1} 只在 {2} 没有成交。", formatNumber(progress.stocks, 0), progress.stocksQuiet, progress.panelSession) : t("能下单的股票有 {0} 只。", formatNumber(progress.stocks, 0))}{gap}{without?.length ? t("还不能下单：{0}。它们的日行情还没有通过验收。", without.join(t("、"))) : null}</li>
            <li>{t("按当天收盘价成交，每笔最多成交当天成交量的十分之一；部分买入时可能带零股。")}</li>
            <li>{t("同一天的委托按提交的先后处理：先提交的买入用不到后提交的卖出换来的现金。")}</li>
            {costRules(progress.costRates).map((rule) => <li key={rule}>{rule}</li>)}
            <li>{t("填了限价，单笔金额、现金和占净值的上限都按限价算。")}</li>
            <li>{t("送转的新股在除权日当天就能卖，评估器要等到下一个交易日。连零股一起卖出全部持仓时，如果当天多出新股，这笔委托会被拒绝，要按新的股数再提交。")}</li>
            <li>{t("现金没有利息。这个账户没有对照的基准。")}</li>
          </ul>
        </details>
      </div>
    </section>
  );
}
