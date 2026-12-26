import { LockKey, ShieldCheck, ShieldWarning, WarningCircle } from "@phosphor-icons/react";
import { StateView } from "../../components/StateView";
import type { PaperAccount } from "../../api/paperAccount";
import { useApi } from "../../hooks/useApi";
import { usePaperAccount } from "../../hooks/usePaperAccount";
import { useMarketDay } from "../../api/dashboard";
import { beijingTime, formatNumber, signed } from "../../utils/format";
import { WorkbenchHeader, WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { Command } from "../workbench/parts";
import { ExecutionEvidence } from "./ExecutionEvidence";
import { OrderForm } from "./OrderForm";
import { CorporateActions, DoneOrders, Holdings, WaitingOrders } from "./OrdersAndHoldings";
import { VenueRuleTable } from "./VenueRuleTable";
import { BY_HAND, DIVIDENDS_COMMAND, SNAPSHOT_COMMAND, accountBlockers, evidenceDue, killSwitchView, reasonText, unbookedLine } from "./accountState";
import { buildVenueRuleRows, checkName, type VenueRule } from "./venueRules";
import { gap, t, tx } from "../../i18n";

function Unmeasured({ reason, label = t("未记录") }: { reason: string | undefined; label?: string }): JSX.Element {
  return <>{label}<small>{reasonText(reason)}</small></>;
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
            <div><dt>{t("账户")}</dt><dd>{t("网页下单用的模拟账户")}</dd></div>
            <div><dt>{t("初始资金")}</dt><dd>{tx("{0} 元{1}", formatNumber(identity.initialCash, 0), <small>{identity.accountInstanceId ? t("来自账户身份文件") : t("启动服务时设定")}</small>)}</dd></div>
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
            <div><dt>{t("估值行情")}</dt><dd>{account.holdings.length ? t("{0} 只股票有价格", risk.valuationMarks.count) : t("没有持仓，不需要估值价格")}</dd></div>
          </dl>
        </div>
      </section>
    </aside>
  );
}

/** Value, cash and gain, with the day they stand at. */
function Figures({ account }: { account: PaperAccount }): JSX.Element {
  const { riskState: { nav, reasons }, progress: { closedSession }, holdings, initialCash } = account;
  const stale = holdings.reduce((sum, row) => sum + (row.priceDate === closedSession ? 0 : row.value ?? 0), 0);
  const floating = holdings.reduce((sum, row) => sum + (row.profit ?? 0), 0);
  const valued = !closedSession ? t("还没有经过交易日") : stale ? t("按 {0} 的收盘价估值，其中 {1} 元按更早的收盘价", closedSession, formatNumber(stale)) : t("按 {0} 的收盘价估值", closedSession);
  return (
    <div className="paper-figures">
      <WorkbenchMetricStrip metrics={[
        { label: t("净值（元）"), value: nav === null ? t("未测量") : formatNumber(nav), detail: nav === null ? reasonText(reasons.nav)
          : account.latentDividendTax ? t("{0}；没有扣除全部卖出时要交的红利税 {1}", valued, formatNumber(account.latentDividendTax)) : valued },
        { label: t("现金（元）"), value: formatNumber(account.cash), detail: t("累计另付费用 {0}；累计滑点 {1}，已经算在成交价里", formatNumber(account.totalFees), formatNumber(account.totalSlippage)) },
        { label: t("开户以来的盈亏（元）"), value: nav === null ? t("未测量") : signed(nav - initialCash), detail: nav === null ? reasonText(reasons.nav)
          : t("{0}%，{1}已实现 {2}，浮动 {3}", signed((nav / initialCash - 1) * 100), closedSession ? t("截至 {0} 收盘。", closedSession) + gap : "", signed(account.realisedPnl), signed(floating)) },
      ]} />
    </div>
  );
}

/** What the promised day hangs on while no schedule takes the closing snapshots. An account that has stopped has its own commands. */
function ByHand({ account }: { account: PaperAccount }): JSX.Element | null {
  const { shell, progress: { blocked, evidence, snapshotByHand } } = account;
  if (!snapshotByHand || blocked) return null;
  const due = evidenceDue(account);
  return (
    <div id={BY_HAND} className={evidence ? "paper-by-hand paper-notice" : "paper-by-hand"}>
      <p><strong>{due?.tone ? t("需要处理：{0}。", due.words) : evidence ? t("前提是你手工采了收盘快照。") : t("买入成交以后，要靠你手工采收盘快照。")}</strong>{gap}
        {evidence?.unbooked ? <>{unbookedLine(evidence)}{gap}</> : null}
        {evidence?.nextSnapshot ? t("持有股票时，每个交易日北京时间 16:20 到 24 点（日本时间 17:20 到次日 1 点）要先后运行下面两条命令，下一次是 {0}。", evidence.nextSnapshot)
          : t("从成交后的下一个交易日起，只要还持有股票，每个交易日北京时间 16:20 到 24 点（日本时间 17:20 到次日 1 点）都要先后运行下面两条命令。")}{gap}
        {t("漏了一天不能补采：账户停在前一个交易日，后面的委托也不处理，直到重新取得全市场的复权因子，那要几个小时。")}</p>
      <ol>
        <li>{t("采当天的收盘快照：")}<Command>{`${shell} ${SNAPSHOT_COMMAND}`}</Command></li>
        <li>{t("读除权除息的持仓的分红页面，多数日子没有，马上结束：")}<Command>{`${shell} ${DIVIDENDS_COMMAND}`}</Command></li>
      </ol>
    </div>
  );
}

function AccountView({ account }: { account: PaperAccount }): JSX.Element {
  const rules = useApi<VenueRule[]>(["risk-rules"], "/risk/rules");
  const tracked = useMarketDay().data?.data?.tracked;
  const { riskState: risk, progress } = account;
  const blockers = accountBlockers(account);
  const { nextSession, resultOn } = progress;
  const possible = nextSession && resultOn ? t("现在提交的委托算 {0} 的：能成交的话，按当天收盘价成交。结果在 {1} 中午前后（北京时间）能看到。", nextSession, resultOn) : null;
  return (
    <>
      {blockers.length ? (
        <section className="atlas-surface" data-rail={risk.killSwitch.active || !risk.riskEngineAttached ? "danger" : "warning"} aria-labelledby="paper-orders-title">
          <header className="atlas-surface-header"><h2 id="paper-orders-title">{t("现在能不能下单")}</h2></header>
          <ul className="paper-blockers">
            {blockers.map(({ text, next, commands }) => <li key={text}><strong>{text}</strong><span>{next}</span>{commands?.map((command) => <Command key={command}>{`${account.shell} ${command}`}</Command>)}</li>)}
            {possible ? <li><span>{possible}</span></li> : null}
          </ul>
          <ByHand account={account} />
        </section>
      ) : <section className="paper-status" aria-label={t("现在能不能下单")}><p>{possible}</p><ByHand account={account} /></section>}
      <Figures account={account} />
      <div className="atlas-split">
        <div className="atlas-stack">
          <OrderForm progress={progress} writable={account.writable} without={tracked?.without} />
          <WaitingOrders byHand={progress.snapshotByHand} />
          {account.holdings.length ? <Holdings account={account} /> : null}
          <DoneOrders />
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
            <p>{t("{0}。净值、回撤和熔断都是未知，不能当作没有触发。", query.error?.message.replace(/[。.]$/, "") ?? t("响应里缺少账户身份或风险状态"))}</p>
            <button type="button" className="atlas-action" onClick={() => void query.refetch()}>{t("重新读取")}</button>
          </div>
        ) : <AccountView account={readable} />}
    </div>
  );
}
