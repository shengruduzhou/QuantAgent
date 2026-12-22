import { LockKey, ShieldCheck, ShieldWarning, WarningCircle } from "@phosphor-icons/react";
import { StateView } from "../../components/StateView";
import type { PaperAccount } from "../../api/paperAccount";
import { useApi } from "../../hooks/useApi";
import { usePaperAccount } from "../../hooks/usePaperAccount";
import { chinaTime, formatNumber, formatPercent } from "../../utils/format";
import { WorkbenchHeader, WorkbenchMetricStrip } from "../workbench/InstitutionalWorkbench";
import { ExecutionEvidence } from "./ExecutionEvidence";
import { VenueRuleTable } from "./VenueRuleTable";
import { accountBlockers, killSwitchView, reasonText } from "./accountState";
import { buildVenueRuleRows, sessionLoss, type VenueRule } from "./venueRules";

function Unmeasured({ reason, label = "未记录" }: { reason: string | undefined; label?: string }): JSX.Element {
  return <>{label}<small title={reason}>{reasonText(reason)}</small></>;
}

function AccountFacts({ account }: { account: PaperAccount }): JSX.Element {
  const { accountIdentity: identity, riskState: risk } = account;
  const check = risk.lastPortfolioCheck;
  return (
    <aside className="atlas-stack" aria-label="账户证据">
      <section className="atlas-surface">
        <header className="atlas-surface-header"><h3>账户身份</h3></header>
        <div className="atlas-surface-body">
          <dl className="atlas-facts">
            <div><dt>组合</dt><dd><code>{identity.portfolioId}</code></dd></div>
            <div><dt>初始资金</dt><dd>{formatNumber(identity.initialCash, 0)} 元<small>{identity.accountInstanceId ? "来自账户身份文件" : "来自进程配置"}</small></dd></div>
            <div><dt>账户实例</dt><dd>{identity.accountInstanceId ? <code>{identity.accountInstanceId}</code> : <Unmeasured reason={identity.reasons.accountInstanceId} />}</dd></div>
            {identity.identitySha256 ? <div><dt>身份哈希</dt><dd><code>{identity.identitySha256}</code></dd></div> : null}
          </dl>
        </div>
      </section>
      <section className="atlas-surface">
        <header className="atlas-surface-header"><h3>最近一次组合检查</h3></header>
        <div className="atlas-surface-body">
          <dl className="atlas-facts">
            <div><dt>结果</dt><dd>{check ? <>{check.approved ? "通过" : "未通过"}<small>{chinaTime(check.decided_at)}</small></> : <Unmeasured label="没有运行过" reason={risk.reasons.lastPortfolioCheck} />}</dd></div>
            {check?.failed_checks.length ? <div><dt>未过项</dt><dd><code>{check.failed_checks.join("、")}</code></dd></div> : null}
            <div><dt>估值行情</dt><dd>{risk.valuationMarks.count} 只股票有价格</dd></div>
          </dl>
        </div>
      </section>
    </aside>
  );
}

function AccountView({ account }: { account: PaperAccount }): JSX.Element {
  const rules = useApi<VenueRule[]>(["risk-rules"], "/risk/rules");
  const { riskState: risk } = account;
  const limits = risk.limits;
  const positions = Object.entries(account.positions);
  const loss = sessionLoss(account);
  const turnover = risk.sessionTurnover?.fractionOfNav ?? null;
  const against = (limit: number | null | undefined): string => (limit == null ? "没有上限" : `上限 ${formatPercent(limit, 0)}`);
  const measure = (value: number | null, limit: number | null | undefined, reason: string | undefined): { value: string; detail: string } =>
    value === null ? { value: "未测量", detail: reasonText(reason) } : { value: formatPercent(value), detail: against(limit) };
  const blockers = accountBlockers(account);
  return (
    <>
      {blockers.length ? (
        <section className="atlas-surface" data-rail={risk.killSwitch.active || !risk.riskEngineAttached ? "danger" : "warning"} aria-label="需要处理">
          <ul className="paper-blockers">{blockers.map((blocker) => <li key={blocker.text}><strong>{blocker.text}</strong><span>{blocker.next}</span></li>)}</ul>
        </section>
      ) : null}
      <WorkbenchMetricStrip metrics={[
        { label: "净值（元）", value: risk.nav === null ? "未测量" : formatNumber(risk.nav), detail: risk.nav === null ? reasonText(risk.reasons.nav) : `已实现盈亏 ${formatNumber(account.realisedPnl)}` },
        { label: "现金（元）", value: formatNumber(account.cash), detail: `累计费用 ${formatNumber(account.totalFees)}` },
        { label: "持仓", value: `${positions.length} 只` },
        { label: "回撤", ...measure(risk.drawdownFromPeak, limits?.max_drawdown, risk.reasons.drawdownFromPeak ?? risk.reasons.riskEngine) },
        { label: "当日亏损", ...measure(loss, limits?.max_daily_loss_fraction, risk.reasons.riskEngine ?? risk.reasons.nav ?? risk.reasons.sessionStartEquity) },
        { label: "当日换手", ...measure(turnover, limits?.max_daily_turnover, risk.reasons.riskEngine ?? risk.reasons.sessionTurnover ?? risk.reasons.nav) },
      ]} />
      <div className="atlas-split">
        <div className="atlas-stack">
          <section className="atlas-surface" aria-label="限额">
            {rules.data?.data.length ? <VenueRuleTable rows={buildVenueRuleRows(rules.data.data, account)} />
              : <StateView state={rules.isPending ? "loading" : "error"} title={rules.isPending ? undefined : "读不到限额"} detail={rules.error?.message ?? "正在读取限额。"} />}
          </section>
          {positions.length ? (
            <section className="atlas-surface" aria-label="持仓">
              <table className="atlas-grid"><thead><tr><th scope="col">证券代码</th><th scope="col" className="num">股数</th></tr></thead><tbody>{positions.map(([symbol, shares]) => <tr key={symbol}><td>{symbol}</td><td className="num">{typeof shares === "number" ? formatNumber(shares, 0) : "未记录"}</td></tr>)}</tbody></table>
            </section>
          ) : null}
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
        eyebrow="本地模拟"
        title="纸面账户"
        description="下单接口自己的模拟账户：没有真实资金，也没有实盘通道。"
        actions={<>
          <span className="atlas-chip" data-tone={kill.tone} title={kill.detail}>{kill.tone === "success" ? <ShieldCheck size={12} aria-hidden="true" /> : <ShieldWarning size={12} aria-hidden="true" />}{kill.label}</span>
          <span className="atlas-chip" data-tone={live === false ? "success" : live ? "danger" : "warning"}>{live === false ? <LockKey size={12} aria-hidden="true" /> : <WarningCircle size={12} aria-hidden="true" />}{live === false ? "实盘已禁用" : live ? "实盘可用" : "实盘状态未知"}</span>
        </>}
      />
      {query.isPending ? <StateView state="loading" detail="正在读取纸面账户。" />
        : !readable ? (
          <div className="atlas-empty" role="alert">
            <strong>读不到纸面账户</strong>
            <p>{query.error?.message ?? "响应里缺少账户身份或风险状态"}。净值、回撤和熔断都是未知，不能当作没有触发。</p>
            <button type="button" className="atlas-action" onClick={() => void query.refetch()}>重新读取</button>
          </div>
        ) : <AccountView account={readable} />}
    </div>
  );
}
