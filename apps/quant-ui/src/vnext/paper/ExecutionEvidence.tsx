import type { ReactNode } from "react";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatNumber } from "../../utils/format";

type EvidenceState = "valid" | "invalid" | "unavailable";

/** The fields of `/api/paper/execution-evidence` this panel reads. */
export interface PaperExecutionEvidence {
  journal: { state: EvidenceState; path: string; recordCount: number; unresolvedCount: number; reason?: string | null };
  accountIdentity: { state: EvidenceState; portfolioId?: string | null; reason?: string | null };
  canonicalPrefix: { state: EvidenceState; boundTerminalCount: number; legacyBoundTerminalCount: number; legacyUnboundTerminalCount: number; reason?: string | null };
  summary: {
    attention: "ok" | "warning" | "critical" | "pending" | "unavailable";
    latestStatus?: string | null;
    latestDecisionKind?: string | null;
    latestSignalDate?: string | null;
    latestExecutionDate?: string | null;
    sessionClosed?: boolean | null;
    orderCount?: number | null;
    fillCount?: number | null;
    navBefore?: number | null;
    navAfter?: number | null;
  };
  records: Array<{ sequence: number; signalDate: string; executionDate: string; status: string; recordedAt: string; recordSha256: string }>;
  operatorTruth: {
    paperExecutionEvidence: boolean;
    accountIdentityVerified: boolean;
    canonicalExecutionPrefixCertified: boolean;
    productionLiveCertified: boolean;
    authoritativeCalendarCertified: boolean;
  };
}

const STATUS: Record<string, string> = {
  execution_started: "已开始，没有结束",
  execution_observed: "已执行",
  execution_blocked: "被风控或市场条件拦下",
  missed_execution_session: "错过了应当执行的交易日",
  execution_indeterminate: "结果不确定，账户冻结",
  execution_reconciled: "结果不确定，已由操作员对账",
  legacy_terminal_bound: "旧记录，由操作员绑定到账本",
  daily_decision_frozen: "当日决策已冻结，等待执行",
  staged_uncommitted: "目标已暂存，没有提交",
};

const yesNo = (value: boolean | null | undefined): string => (value === null || value === undefined ? "未记录" : value ? "是" : "否");

/** The one sentence that matters; an unresolved attempt outranks a newer success. */
function headline({ journal, accountIdentity, canonicalPrefix, summary }: PaperExecutionEvidence): { text: string; critical: boolean } {
  if (accountIdentity.state === "invalid") return { text: `账户身份校验失败：${accountIdentity.reason ?? "没有原因"}`, critical: true };
  if (canonicalPrefix.state === "invalid") return { text: `执行记录与账本对不上：${canonicalPrefix.reason ?? "没有原因"}`, critical: true };
  if (journal.state === "invalid") return { text: `执行记录校验失败：${journal.reason ?? "没有原因"}`, critical: true };
  if (journal.unresolvedCount) return { text: `有 ${journal.unresolvedCount} 次执行开始后没有结束，不能把最近一次成功当作账户正常。`, critical: true };
  if (summary.latestStatus === "daily_decision_frozen" && summary.latestDecisionKind === "no_target") return { text: "当日决策是不交易，已冻结。", critical: false };
  return { text: STATUS[summary.latestStatus ?? ""] ?? summary.latestStatus ?? "没有执行记录", critical: summary.attention === "critical" };
}

function Fact({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}

function Evidence({ evidence }: { evidence: PaperExecutionEvidence }): JSX.Element {
  const { journal, canonicalPrefix, summary, records, operatorTruth } = evidence;
  const { text, critical } = headline(evidence);
  const change = summary.navBefore == null || summary.navAfter == null ? "未记录" : `${formatNumber(summary.navAfter - summary.navBefore)} 元`;
  return (
    <>
      <p className="paper-headline" role={critical ? "alert" : "status"}>{text}</p>
      <dl className="atlas-facts">
        <Fact label="最近一次">{summary.latestSignalDate ?? "未知"} 的信号，{summary.latestExecutionDate ?? "未知"} 执行<small>委托 {summary.orderCount ?? "未记录"}，成交 {summary.fillCount ?? "未记录"}，净值变化 {change}，会话已收盘：{yesNo(summary.sessionClosed)}</small></Fact>
        <Fact label="执行证据">{yesNo(operatorTruth.paperExecutionEvidence)}<small>{journal.path}，{journal.recordCount} 条</small></Fact>
        <Fact label="账户身份已核验">{yesNo(operatorTruth.accountIdentityVerified)}</Fact>
        <Fact label="与账本一致">{yesNo(operatorTruth.canonicalExecutionPrefixCertified)}<small>自动绑定 {canonicalPrefix.boundTerminalCount}，操作员绑定 {canonicalPrefix.legacyBoundTerminalCount}，未绑定 {canonicalPrefix.legacyUnboundTerminalCount}</small></Fact>
        <Fact label="交易日历已认证">{yesNo(operatorTruth.authoritativeCalendarCertified)}</Fact>
        <Fact label="实盘风控已认证">{yesNo(operatorTruth.productionLiveCertified)}<small>纸面结果再好也不等于可以实盘。</small></Fact>
      </dl>
      {records.length ? (
        <div className="atlas-scroll-x">
          <table className="atlas-grid" aria-label="最近的执行记录">
            <thead><tr><th scope="col" className="num">序号</th><th scope="col">信号日</th><th scope="col">执行日</th><th scope="col">结果</th><th scope="col">记录时间</th></tr></thead>
            <tbody>{records.map((record) => <tr key={record.sequence} title={record.recordSha256}><td className="num">{record.sequence}</td><td>{record.signalDate}</td><td>{record.executionDate}</td><td>{STATUS[record.status] ?? record.status}</td><td>{chinaTime(record.recordedAt)}</td></tr>)}</tbody>
          </table>
        </div>
      ) : null}
    </>
  );
}

/** The continuous paper loop's own journal; a different account from the order API's. */
export function ExecutionEvidence(): JSX.Element {
  const query = useApi<PaperExecutionEvidence>(["paper-execution-evidence"], "/paper/execution-evidence", { limit: 6 }, { refetchInterval: 60_000 });
  const evidence = query.data?.data;
  return (
    <section className="atlas-surface" aria-labelledby="execution-evidence-title">
      <header className="atlas-surface-header"><h3 id="execution-evidence-title">连续纸面循环</h3><small>独立账户，不是上面这个</small></header>
      <div className="atlas-surface-body atlas-stack">
        {query.isPending ? <StateView state="loading" detail="正在校验执行记录。" />
          : query.isError || !evidence ? <p role="alert">读不到执行记录（{query.error?.message ?? "接口没有返回内容"}）。执行状态未知。</p>
            : evidence.journal.state === "unavailable" ? <p role="status">从未运行，没有执行记录。<code>quantagent paper-run-loop</code> 运行后会写入 {evidence.journal.path}。</p>
              : <Evidence evidence={evidence} />}
      </div>
    </section>
  );
}
