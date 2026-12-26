import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { sendPaperOrder, type PaperCostKind, type PaperOrderDraft, type PaperPreview, type PaperProgress } from "../../api/paperAccount";
import { useApi } from "../../hooks/useApi";
import { PAPER_ACCOUNT_QUERY_KEY, PAPER_SUBMISSIONS_QUERY_KEY } from "../../hooks/usePaperAccount";
import { formatNumber } from "../../utils/format";
import { newId } from "../../utils/id";
import { t, tx } from "../../i18n";
import { StockSearch } from "../market/StockSearch";
import { SelectField, TextField } from "../workbench/fields";
import { Fact } from "../workbench/parts";

const COST: Record<PaperCostKind, string> = {
  slippage: t("滑点"), impact: t("冲击成本"), commission: t("佣金"), stampDuty: t("印花税"), transferFee: t("过户费"), dividendTax: t("红利税"),
};

export const totalCost = (costs: Record<PaperCostKind, number>): number => Object.values(costs).reduce((sum, cost) => sum + cost, 0);
/** "佣金 5.00、过户费 0.10", without the kinds that cost nothing. */
export const costKinds = (costs: Record<PaperCostKind, number>): string =>
  (Object.keys(COST) as PaperCostKind[]).filter((kind) => costs[kind] >= 0.005).map((kind) => `${COST[kind]} ${formatNumber(costs[kind])}`).join(t("、"));

const EMPTY = (): PaperOrderDraft => ({ key: newId("order"), symbol: "", side: "BUY", quantity: 0, limitPrice: null });
const figure = (text: string, whole: boolean): string | null => {
  const value = Number(text.replace(/[,，]/g, ""));
  return text === "" ? "" : value > 0 && Number.isFinite(value) && (!whole || Number.isInteger(value)) ? String(value) : null;
};

/** What the order would cost at the last close. The price of its own session is not known to anyone yet. */
function Estimate({ preview }: { preview: PaperPreview }): JSX.Element {
  const { last, announced, estimate, session, refusals, sendable, limitPrice } = preview;
  return (
    <>
      <dl className="atlas-facts" data-columns="2">
        <Fact label={t("成交日")}>{session}<small>{t("按当天收盘价成交，当天 14:57 之前可以撤回")}</small></Fact>
        {last ? <Fact label={t("最近收盘价")}>{t("{0} 元", formatNumber(last.close))}<small>{last.date}</small></Fact> : null}
        {estimate ? <>
          <Fact label={t("估计成交价")}>{t("{0} 元", formatNumber(estimate.price, 3))}<small>{estimate.quantity < preview.quantity ? t("含滑点。按最近一天的成交量，只能成交 {0} 股", formatNumber(estimate.quantity, 0)) : t("含滑点")}</small></Fact>
          <Fact label={t("估计成交金额")}>{t("{0} 元", formatNumber(estimate.notional))}</Fact>
          <Fact label={t("估计成本")}>{t("{0} 元", formatNumber(totalCost(estimate.costs)))}<small>{costKinds(estimate.costs)}</small></Fact>
          <Fact label={t("成交后的现金")}>{t("{0} 元", formatNumber(estimate.cashAfter))}<small>{t("没有计入其他等待中的委托")}</small></Fact>
        </> : null}
      </dl>
      {announced ? <p className="paper-warning" role="status">{t("那天除权除息，公告为每股现金 {0} 元、送转 {1} 股，参考价会变，限价可能因此被拒绝。这里的估计和检查仍按最近的收盘价。", formatNumber(announced.cash, 3), formatNumber(announced.newShares, 3))}</p> : null}
      {refusals.length ? <p className="paper-warning" role="status">{sendable ? t("按最近的收盘价，这笔委托会被拒绝：{0}。没有计入其他等待中的委托。", refusals.map(({ text }) => text).join(t("；"))) : t("不能提交：{0}。", refusals.map(({ text }) => text).join(t("；")))}</p>
        : limitPrice && estimate && (preview.side === "BUY" ? estimate.price > limitPrice : estimate.price < limitPrice)
          ? <p className="paper-warning" role="status">{t("按最近的收盘价，估计成交价达不到限价。当天仍达不到就不成交。")}</p> : null}
    </>
  );
}

/** One order for the next session. It is sent only once its costs are on the page. */
export function OrderForm({ progress, writable }: { progress: PaperProgress; writable: boolean }): JSX.Element {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState(EMPTY);
  // A changed order is another order; the same one sent again after a lost answer is not.
  const change = (part: Partial<PaperOrderDraft>): void => {
    send.reset();
    setDraft((last) => ({ ...last, ...part, key: newId("order") }));
  };
  const { symbol, side, quantity, limitPrice } = draft;
  const query = useApi<PaperPreview>(["paper-preview"], symbol && quantity ? "/paper/orders/preview" : null, { symbol, side, quantity, limitPrice }, { staleTime: 5_000 });
  const preview = query.data?.data;
  const send = useMutation({
    mutationFn: sendPaperOrder,
    onSuccess: () => {
      setDraft(EMPTY());
      void queryClient.invalidateQueries({ queryKey: PAPER_ACCOUNT_QUERY_KEY });
      void queryClient.invalidateQueries({ queryKey: PAPER_SUBMISSIONS_QUERY_KEY });
    },
  });
  return (
    <section className="atlas-surface" aria-labelledby="paper-form-title">
      <header className="atlas-surface-header"><h2 id="paper-form-title">{t("下一笔纸面委托")}</h2><small>{progress.nextSession ? t("成交日 {0}", progress.nextSession) : t("成交日未知")}</small></header>
      <div className="atlas-surface-body paper-form">
        <StockSearch symbol={symbol} onPick={(picked) => change({ symbol: picked })} />
        <form onSubmit={(event) => { event.preventDefault(); if (preview?.sendable) send.mutate(draft); }}>
          <div className="atlas-form">
            <SelectField label={t("买卖")} value={side} options={[["BUY", t("买入")], ["SELL", t("卖出")]]} onChange={(next) => change({ side: next })} />
            <TextField label={t("股数")} hint={t("买入按 100 股一手")} inputMode="decimal" value={quantity ? String(quantity) : ""} parse={(text) => figure(text, true)} onCommit={(text) => change({ quantity: Number(text) })} />
            <TextField label={t("限价（元）")} hint={t("可以不填。成交价含滑点，也不能越过它；金额、现金和仓位的上限按限价算")} inputMode="decimal" value={limitPrice ? String(limitPrice) : ""} parse={(text) => figure(text, false)} onCommit={(text) => change({ limitPrice: Number(text) || null })} />
          </div>
          {!symbol || !quantity ? <p>{t("选好股票、填好股数，这里会先列出价格和成本。")}</p>
            : query.error ? <p role="alert">{query.error.message}</p>
              : preview ? <><h3>{preview.name ?? preview.symbol} <small>{preview.symbol}{preview.industry ? ` · ${preview.industry}` : ""}</small></h3><Estimate preview={preview} /></>
                : <p role="status">{t("正在估算。")}</p>}
          <button type="submit" className="atlas-action" data-variant="primary" disabled={!writable || !preview?.sendable || send.isPending}>{send.isPending ? t("正在提交") : side === "BUY" ? t("提交买入委托") : t("提交卖出委托")}</button>
          {send.error ? <p role="alert">{send.error.message}</p> : send.data ? <p role="status">{tx("已提交，等 {0} 的收盘价。在下面的委托里可以撤回。", send.data.data.request.tradeDate)}</p> : null}
        </form>
        <details>
          <summary>{t("成交和记账的约定")}</summary>
          <ul>
            <li>{t("按当天收盘价成交，每笔最多成交当天成交量的十分之一；部分买入时可能带零股。")}</li>
            <li>{t("同一天的委托按提交的先后处理：先提交的买入用不到后提交的卖出换来的现金。")}</li>
            <li>{t("送转的新股在除权日当天就能卖，评估器要等到下一个交易日。连零股一起卖出全部持仓时，如果当天多出新股，这笔委托会被拒绝，要按新的股数再提交。")}</li>
            <li>{t("现金没有利息。这个账户没有对照的基准。")}</li>
          </ul>
        </details>
      </div>
    </section>
  );
}
