import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { describeReason } from "../../api/paperAccount";
import { usePaperAccount } from "../../hooks/usePaperAccount";
import { formatNumber, formatPercent } from "../../utils/format";
import { killSwitchView } from "../paper/PaperAccountRiskCard";

/** The paper venue's own account in four facts; the full reading is on 纸面执行. */
export function PaperAccountStrip(): JSX.Element {
  const query = usePaperAccount();
  const account = query.isError ? undefined : query.data?.data;
  const risk = account?.riskState;
  const kill = risk ? killSwitchView(risk) : null;
  const positions = Object.keys(account?.positions ?? {}).length;
  const blockers = risk ? [
    risk.killSwitch.active ? `熔断已触发：${risk.killSwitch.reason ?? "没有记录原因"}` : null,
    risk.industryLimit?.mode === "refuse_unmeasured" ? "买入全部被拒：没有行业映射，行业集中度无法测量" : null,
    risk.unpriceableSymbols.length ? `无法估值：${risk.unpriceableSymbols.join("、")}` : null,
    account && !account.writable ? "账本只读：另一个进程持有写锁" : null,
  ].filter((item): item is string => item !== null) : [];
  return (
    <section className="atlas-surface" data-rail={risk && !blockers.length && kill?.tone === "success" ? undefined : "warning"} aria-labelledby="paper-strip-title">
      <header className="atlas-surface-header"><h3 id="paper-strip-title">本地纸面账户</h3><Link className="ops-link" to="/t-plus-one">纸面执行 <ArrowRight size={12} aria-hidden="true" /></Link></header>
      <div className="ops-paper">
        {query.isPending ? <p role="status">正在读取纸面账户。</p> : !risk || !kill ? (
          <p role="alert">读不到纸面账户（{query.error?.message ?? "响应不完整"}）。净值、回撤和熔断状态都是未知。</p>
        ) : (
          <>
            <dl>
              <div><dt>净值（元）</dt><dd>{risk.nav === null ? <span title={risk.reasons.nav}>未测量</span> : formatNumber(risk.nav)}</dd></div>
              <div><dt>持仓</dt><dd>{positions} 只</dd></div>
              <div><dt>回撤 / 上限</dt><dd>{risk.drawdownFromPeak === null ? <span title={describeReason(risk.reasons.drawdownFromPeak) ?? undefined}>未测量</span> : formatPercent(risk.drawdownFromPeak)} / {risk.limits?.max_drawdown == null ? "未配置" : formatPercent(risk.limits.max_drawdown, 0)}</dd></div>
              <div><dt>熔断</dt><dd><span className="ops-state" data-tone={kill.tone}>{risk.killSwitch.active ? "已触发" : risk.riskEngineAttached ? "待命" : "未接入"}</span></dd></div>
            </dl>
            {blockers.map((blocker) => <p key={blocker}>{blocker}</p>)}
            <small>这是下单接口自己的账户，与每日流水线的候选组合无关。</small>
          </>
        )}
      </div>
    </section>
  );
}
