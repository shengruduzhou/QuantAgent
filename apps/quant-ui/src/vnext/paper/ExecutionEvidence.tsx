import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatNumber } from "../../utils/format";
import { DataTable } from "../workbench/DataTable";
import { Fact, Path } from "../workbench/parts";
import { t, tx } from "../../i18n";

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
  execution_started: t("已开始，没有结束"),
  execution_observed: t("已执行"),
  execution_blocked: t("被风控或市场条件拦下"),
  missed_execution_session: t("错过了应当执行的交易日"),
  execution_indeterminate: t("结果不确定，账户冻结"),
  execution_reconciled: t("结果不确定，已由操作员对账"),
  legacy_terminal_bound: t("旧记录，由操作员绑定到账本"),
  daily_decision_frozen: t("当日决策已冻结，等待执行"),
  staged_uncommitted: t("目标已暂存，没有提交"),
};

const yesNo = (value: boolean | null | undefined): string => (value === null || value === undefined ? t("未记录") : value ? t("是") : t("否"));

/** The one sentence that matters; an unresolved attempt outranks a newer success. */
function headline({ journal, accountIdentity, canonicalPrefix, summary }: PaperExecutionEvidence): { text: string; critical: boolean } {
  if (accountIdentity.state === "invalid") return { text: t("账户身份校验失败：{0}", accountIdentity.reason ?? t("没有原因")), critical: true };
  if (canonicalPrefix.state === "invalid") return { text: t("执行记录与账本对不上：{0}", canonicalPrefix.reason ?? t("没有原因")), critical: true };
  if (journal.state === "invalid") return { text: t("执行记录校验失败：{0}", journal.reason ?? t("没有原因")), critical: true };
  if (journal.unresolvedCount) return { text: t("有 {0} 次执行开始后没有结束，不能把最近一次成功当作账户正常。", journal.unresolvedCount), critical: true };
  if (summary.latestStatus === "daily_decision_frozen" && summary.latestDecisionKind === "no_target") return { text: t("当日决策是不交易，已冻结。"), critical: false };
  return { text: STATUS[summary.latestStatus ?? ""] ?? summary.latestStatus ?? t("没有执行记录"), critical: summary.attention === "critical" };
}

function Evidence({ evidence }: { evidence: PaperExecutionEvidence }): JSX.Element {
  const { journal, canonicalPrefix, summary, records, operatorTruth } = evidence;
  const { text, critical } = headline(evidence);
  const change = summary.navBefore == null || summary.navAfter == null ? t("未记录") : t("{0} 元", formatNumber(summary.navAfter - summary.navBefore));
  return (
    <>
      <p className="paper-headline" role={critical ? "alert" : "status"}>{text}</p>
      <dl className="atlas-facts">
        <Fact label={t("最近一次")}>{tx("{0} 的信号，{1} 执行{2}", summary.latestSignalDate ?? t("未知"), summary.latestExecutionDate ?? t("未知"), <small>{t("委托 {0}，成交 {1}，净值变化 {2}，会话已收盘：{3}", summary.orderCount ?? t("未记录"), summary.fillCount ?? t("未记录"), change, yesNo(summary.sessionClosed))}</small>)}</Fact>
        <Fact label={t("执行证据")}>{yesNo(operatorTruth.paperExecutionEvidence)}<small>{tx("{0} 条记录，在 {1}", journal.recordCount, <Path>{journal.path}</Path>)}</small></Fact>
        <Fact label={t("账户身份已核验")}>{yesNo(operatorTruth.accountIdentityVerified)}</Fact>
        <Fact label={t("与账本一致")}>{yesNo(operatorTruth.canonicalExecutionPrefixCertified)}<small>{t("自动绑定 {0}，操作员绑定 {1}，未绑定 {2}", canonicalPrefix.boundTerminalCount, canonicalPrefix.legacyBoundTerminalCount, canonicalPrefix.legacyUnboundTerminalCount)}</small></Fact>
        <Fact label={t("交易日历已认证")}>{yesNo(operatorTruth.authoritativeCalendarCertified)}</Fact>
        <Fact label={t("实盘风控已认证")}>{yesNo(operatorTruth.productionLiveCertified)}<small>{t("纸面结果再好也不等于可以实盘。")}</small></Fact>
      </dl>
      {records.length ? (
        <DataTable
          label={t("最近的执行记录")} rows={records} rowKey={({ sequence }) => String(sequence)}
          columns={[
            { header: t("执行日"), cell: ({ executionDate }) => executionDate },
            { header: t("结果"), short: true, cell: ({ status }) => STATUS[status] ?? status },
            { header: t("信号日"), short: true, cell: ({ signalDate }) => signalDate },
            { header: t("记录（北京时间）"), short: true, cell: ({ recordedAt }) => chinaTime(recordedAt) },
            { header: t("序号"), numeric: true, minor: true, cell: ({ sequence, recordSha256 }) => <span title={recordSha256}>{sequence}</span> },
          ]}
        />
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
      <header className="atlas-surface-header"><h2 id="execution-evidence-title">{t("连续纸面循环")}</h2><small>{t("独立账户，不是上面这个")}</small></header>
      <div className="atlas-surface-body atlas-stack">
        {query.isPending ? <StateView state="loading" detail={t("正在校验执行记录。")} />
          : query.isError || !evidence ? <p role="alert">{t("读不到执行记录（{0}）。执行状态未知。", query.error?.message ?? t("接口没有返回内容"))}</p>
            : evidence.journal.state === "unavailable" ? <>
              <p role="status">{t("从未运行，没有执行记录。")}</p>
              <details><summary>{t("给开发者")}</summary><p>{tx("{0} 运行后会写入 {1}。", <code>quantagent paper-run-loop</code>, <Path>{evidence.journal.path}</Path>)}</p></details>
            </>
              : <Evidence evidence={evidence} />}
      </div>
    </section>
  );
}
