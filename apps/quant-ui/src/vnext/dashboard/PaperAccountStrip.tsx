import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { describeReason } from "../../api/paperAccount";
import { usePaperAccount } from "../../hooks/usePaperAccount";
import { formatNumber, formatPercent } from "../../utils/format";
import { accountBlockers, killSwitchView } from "../paper/accountState";

/** The order API's own account in four facts; the full reading is on 纸面账户. */
export function PaperAccountStrip(): JSX.Element {
  const query = usePaperAccount();
  const account = query.isError ? undefined : query.data?.data;
  const risk = account?.riskState;
  const kill = killSwitchView(risk);
  const positions = Object.keys(account?.positions ?? {}).length;
  const blockers = account?.riskState ? accountBlockers(account) : [];
  return (
    <section className="atlas-surface" data-rail={risk && !blockers.length ? undefined : "warning"} aria-labelledby="paper-strip-title">
      <header className="atlas-surface-header"><h3 id="paper-strip-title">本地纸面账户</h3><Link className="ops-link" to="/paper">纸面账户 <ArrowRight size={12} aria-hidden="true" /></Link></header>
      <div className="ops-paper">
        {query.isPending ? <p role="status">正在读取纸面账户。</p> : !risk ? (
          <p role="alert">读不到纸面账户（{query.error?.message ?? "响应不完整"}）。净值、回撤和熔断状态都是未知。</p>
        ) : (
          <>
            <dl>
              <div><dt>净值（元）</dt><dd>{risk.nav === null ? <span title={risk.reasons.nav}>未测量</span> : formatNumber(risk.nav)}</dd></div>
              <div><dt>持仓</dt><dd>{positions} 只</dd></div>
              <div><dt>回撤 / 上限</dt><dd>{risk.drawdownFromPeak === null ? <span title={describeReason(risk.reasons.drawdownFromPeak) ?? undefined}>未测量</span> : formatPercent(risk.drawdownFromPeak)} / {risk.limits?.max_drawdown == null ? "未配置" : formatPercent(risk.limits.max_drawdown, 0)}</dd></div>
              <div><dt>熔断</dt><dd><span className="ops-state" data-tone={kill.tone}>{kill.label.replace("熔断", "")}</span></dd></div>
            </dl>
            {blockers.map((blocker) => <p key={blocker.text}>{blocker.text}</p>)}
            <small>这是下单接口自己的账户，与每日流水线的候选组合无关。</small>
          </>
        )}
      </div>
    </section>
  );
}
