import { LockKey, ShieldCheck, ShieldWarning, WarningCircle } from "@phosphor-icons/react";
import { StateView } from "../../components/StateView";
import type { PaperAccount } from "../../api/paperAccount";
import { useApi } from "../../hooks/useApi";
import { usePaperAccount } from "../../hooks/usePaperAccount";
import { useMarketDay } from "../../api/dashboard";
import { beijingTime, formatNumber, formatPercent } from "../../utils/format";
import { WorkbenchHeader, WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { ExecutionEvidence } from "./ExecutionEvidence";
import { OrderForm } from "./OrderForm";
import { CorporateActions, Holdings, Submissions } from "./OrdersAndHoldings";
import { VenueRuleTable } from "./VenueRuleTable";
import { accountBlockers, killSwitchView, reasonText, type Blocker } from "./accountState";
import { buildVenueRuleRows, checkName, sessionLoss, type VenueRule } from "./venueRules";
import { t, tx } from "../../i18n";

function Unmeasured({ reason, label = t("未记录") }: { reason: string | undefined; label?: string }): JSX.Element {
  return <>{label}<small title={reason}>{reasonText(reason)}</small></>;
}

function AccountFacts({ account }: { account: PaperAccount }): JSX.Element {
  const { accountIdentity: identity, riskState: risk } = account;
  const check = risk.lastPortfolioCheck;
  return (
    <aside className="atlas-stack" aria-label={t("账户证据")}>
      <section className="atlas-surface">
        <header className="atlas-surface-header"><h2>{t("账户身份")}</h2></header>
        <div className="atlas-surface-body">
          <dl className="atlas-facts">
            <div><dt>{t("账户")}</dt><dd>{tx("网页下单用的模拟账户{0}", <small>{tx("代号 {0}", <code>{identity.portfolioId}</code>)}</small>)}</dd></div>
            <div><dt>{t("初始资金")}</dt><dd>{tx("{0} 元{1}", formatNumber(identity.initialCash, 0), <small>{identity.accountInstanceId ? t("来自账户身份文件") : t("来自进程配置")}</small>)}</dd></div>
            <div><dt>{t("账户编号")}</dt><dd>{identity.accountInstanceId ? <code>{identity.accountInstanceId}</code> : <Unmeasured reason={identity.reasons.accountInstanceId} />}</dd></div>
            {identity.identitySha256 ? <div><dt>{t("身份文件校验码")}</dt><dd><code>{identity.identitySha256}</code></dd></div> : null}
          </dl>
        </div>
      </section>
      <section className="atlas-surface">
        <header className="atlas-surface-header"><h2>{t("最近一次组合检查")}</h2></header>
        <div className="atlas-surface-body">
          <dl className="atlas-facts">
            <div><dt>{t("结果")}</dt><dd>{check ? <>{check.approved ? t("通过") : t("未通过")}<small>{beijingTime(check.decided_at)}</small></> : <Unmeasured label={t("没有运行过")} reason={risk.reasons.lastPortfolioCheck} />}</dd></div>
            {check?.failed_checks.length ? <div><dt>{t("未过项")}</dt><dd>{check.failed_checks.map(checkName).join(t("、"))}</dd></div> : null}
            {risk.industryLimit?.asOf ? <div><dt>{t("行业归属")}</dt><dd>{t("申万一级行业")}<small>{t("变更记录截至 {0}", risk.industryLimit.asOf)}</small></dd></div> : null}
            <div><dt>{t("估值行情")}</dt><dd>{t("{0} 只股票有价格", risk.valuationMarks.count)}</dd></div>
          </dl>
        </div>
      </section>
    </aside>
  );
}

/** When an order trades and for which stocks one can be entered: what the page can do when nothing blocks it. */
function whatIsPossible({ progress }: PaperAccount, without: string[] | undefined): Blocker[] {
  return [
    { text: t("现在提交的委托按 {0} 的收盘价成交。", progress.nextSession), next: t("成交日 9:15 之前提交的算当天，之后的算下一个交易日。没有真实价格就不成交。") },
    { text: t("能下单的股票有 {0} 只。", formatNumber(progress.stocks, 0)), next: without?.length ? t("还不能下单：{0}。等全市场的日行情通过验收才有。", without.join(t("、"))) : "" },
  ];
}

function AccountView({ account }: { account: PaperAccount }): JSX.Element {
  const rules = useApi<VenueRule[]>(["risk-rules"], "/risk/rules");
  const tracked = useMarketDay().data?.data?.tracked;
  const { riskState: risk } = account;
  const limits = risk.limits;
  const { progress, holdings } = account;
  const loss = sessionLoss(account);
  const turnover = risk.sessionTurnover?.fractionOfNav ?? null;
  const against = (limit: number | null | undefined): string => (limit == null ? t("没有上限") : t("上限 {0}", formatPercent(limit, 0)));
  const measure = (value: number | null, limit: number | null | undefined, reason: string | undefined): { value: string; detail: string } =>
    value === null ? { value: t("未测量"), detail: reasonText(reason) } : { value: formatPercent(value), detail: against(limit) };
  const blockers = accountBlockers(account);
  const stale = holdings.reduce((sum, row) => sum + (row.priceDate === progress.closedSession ? 0 : row.value ?? 0), 0);
  return (
    <>
      <section className="atlas-surface" data-rail={!blockers.length ? undefined : risk.killSwitch.active || !risk.riskEngineAttached ? "danger" : "warning"} aria-labelledby="paper-orders-title">
        <header className="atlas-surface-header"><h2 id="paper-orders-title">{t("现在能不能下单")}</h2></header>
        <ul className="paper-blockers">
          {[...blockers, ...(progress.nextSession ? whatIsPossible(account, tracked?.without) : [])].map(({ text, next }) => <li key={text}><strong>{text}</strong><span>{next}</span></li>)}
        </ul>
      </section>
      <WorkbenchMetricStrip metrics={[
        { label: t("净值（元）"), value: risk.nav === null ? t("未测量") : formatNumber(risk.nav), detail: risk.nav === null ? reasonText(risk.reasons.nav) : account.latentDividendTax ? t("已实现盈亏 {0}；没有扣除全部卖出时要交的红利税 {1}", formatNumber(account.realisedPnl), formatNumber(account.latentDividendTax)) : t("已实现盈亏 {0}", formatNumber(account.realisedPnl)) },
        { label: t("现金（元）"), value: formatNumber(account.cash), detail: t("累计成本 {0}：费用 {1}，滑点 {2}", formatNumber(account.totalFees + account.totalSlippage), formatNumber(account.totalFees), formatNumber(account.totalSlippage)) },
        { label: t("持仓"), value: t("{0} 只", holdings.length), detail: !progress.closedSession ? undefined : stale ? t("按 {0} 的收盘价估值，其中 {1} 元按更早的收盘价", progress.closedSession, formatNumber(stale)) : t("按 {0} 的收盘价估值", progress.closedSession) },
        { label: t("回撤"), ...measure(risk.drawdownFromPeak, limits?.max_drawdown, risk.reasons.drawdownFromPeak ?? risk.reasons.riskEngine) },
        { label: t("当日亏损"), ...measure(loss, limits?.max_daily_loss_fraction, risk.reasons.riskEngine ?? risk.reasons.nav ?? risk.reasons.sessionStartEquity) },
        { label: t("当日换手"), ...measure(turnover, limits?.max_daily_turnover, risk.reasons.riskEngine ?? risk.reasons.sessionTurnover ?? risk.reasons.nav) },
      ]} />
      <div className="atlas-split">
        <div className="atlas-stack">
          <OrderForm progress={progress} writable={account.writable} />
          <Submissions />
          {holdings.length ? <Holdings account={account} /> : null}
          {account.corporateActions.length ? <CorporateActions rows={account.corporateActions} /> : null}
          <section className="atlas-surface" aria-label={t("限额")}>
            {rules.data?.data.length ? <VenueRuleTable rows={buildVenueRuleRows(rules.data.data, account)} />
              : <StateView state={rules.isPending ? "loading" : "error"} title={rules.isPending ? undefined : t("读不到限额")} detail={rules.error?.message ?? t("正在读取限额。")} />}
          </section>
          <ExecutionEvidence />
        </div>
        <AccountFacts account={account} />
      </div>
    </>
  );
}

/** The order API's own simulated account: what it holds, its limits, what stops it. */
export function PaperAccountPage(): JSX.Element {
  const query = usePaperAccount();
  // A failed refresh leaves old data in the cache; the state is unknown again.
  const account = query.isError ? undefined : query.data?.data;
  const readable = account?.riskState && account.accountIdentity ? account : undefined;
  const kill = killSwitchView(readable?.riskState);
  const live = readable?.mode?.live_trading_available;
  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader
        title={t("纸面账户")}
        description={t("模拟账户，没有真实资金，也没有实盘通道。")}
        actions={<>
          <span className="atlas-chip" data-tone={kill.tone} title={kill.detail}>{kill.tone === "success" ? <ShieldCheck size={12} aria-hidden="true" /> : <ShieldWarning size={12} aria-hidden="true" />}{kill.label}</span>
          <span className="atlas-chip" data-tone={live === false ? "success" : live ? "danger" : "warning"}>{live === false ? <LockKey size={12} aria-hidden="true" /> : <WarningCircle size={12} aria-hidden="true" />}{live === false ? t("实盘已禁用") : live ? t("实盘可用") : t("实盘状态未知")}</span>
        </>}
      />
      {query.isPending ? <StateView state="loading" detail={t("正在读取纸面账户。")} />
        : !readable ? (
          <div className="atlas-empty" role="alert">
            <strong>{t("读不到纸面账户")}</strong>
            <p>{t("{0}。净值、回撤和熔断都是未知，不能当作没有触发。", query.error?.message ?? t("响应里缺少账户身份或风险状态"))}</p>
            <button type="button" className="atlas-action" onClick={() => void query.refetch()}>{t("重新读取")}</button>
          </div>
        ) : <AccountView account={readable} />}
    </div>
  );
}
