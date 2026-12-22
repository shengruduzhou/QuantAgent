import type { ReactNode } from "react";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatNumber } from "../../utils/format";
import { WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { readinessName, readinessReason, readinessSource, readinessState, worstFirst, type ReadinessCard } from "./readiness";

interface Unknown { status: "unknown"; reason: string; sourcePath: string }

interface BlindTest {
  status: "ready";
  recordedAt: string | null;
  validDays: number | null;
  requiredDays: number | null;
  recordedDays: number | null;
  lastValidDate: string | null;
  ledgerChainValid: boolean | null;
  ledgerRecords: number | null;
  scoringCertificatePasses: boolean | null;
  /** null when the record carries no access audit; that is not "0 accesses". */
  nonRoutineAccesses: number | null;
  firstRead: { requiredSessions: number | null; panelIntegrity: "ok" | "warning" | "failed" | "unknown"; sourcePath: string };
  sourcePath: string;
}

interface ResearchDataset {
  status: "ready";
  certificate: string | null;
  generatedAt: string | null;
  rows: number | null;
  symbols: number | null;
  dateRange: [string, string] | null;
  checks: number;
  failedChecks: string[];
  trainingPermitted: boolean;
  researchClaimsPermitted: boolean;
  stUncoveredExchanges: string[] | null;
  sourcePath: string;
}

export interface GovernanceStatus {
  blindTest: BlindTest | Unknown;
  dataset: ResearchDataset | Unknown;
}

const EXCHANGES: Record<string, string> = { SH: "沪市", SZ: "深市", BJ: "北交所" };

function Fact({ label, children }: { label: string; children: ReactNode }): JSX.Element {
  return <div><dt>{label}</dt><dd>{children}</dd></div>;
}

const count = (value: number | null, unit: string): string => (value === null ? "未记录" : `${formatNumber(value, 0)} ${unit}`);
const verdict = (value: boolean | null, yes: string, no: string): string => (value === null ? "未记录" : value ? yes : no);

function Reasons({ codes }: { codes: string[] }): JSX.Element | null {
  if (!codes.length) return null;
  if (codes.length === 1) return <>{readinessReason(codes[0])}</>;
  return (
    <details>
      <summary>{codes.length} 项要求没有满足</summary>
      <ul className="reason-list">{codes.map((code) => <li key={code}>{readinessReason(code)}</li>)}</ul>
    </details>
  );
}

function ReadinessTable({ cards }: { cards: ReadinessCard[] }): JSX.Element {
  return (
    <div className="atlas-scroll-x">
      <table className="atlas-grid" aria-label="上线条件">
        <thead><tr><th scope="col">条件</th><th scope="col">状态</th><th scope="col">依据</th></tr></thead>
        <tbody>
          {worstFirst(cards).map((card) => {
            const { label, tone } = readinessState(card);
            const source = readinessSource(card);
            return (
              <tr key={card.key}>
                <td><strong>{readinessName(card)}</strong></td>
                <td><span className="atlas-chip" data-tone={tone}>{label}</span></td>
                <td><Reasons codes={card.reasons} />{source ? <small><code>{source}</code></small> : null}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function firstRead({ panelIntegrity, requiredSessions }: BlindTest["firstRead"]): JSX.Element {
  const rule = `要求至少 ${requiredSessions ?? "未记录的"} 个交易日，且数据完整。`;
  if (panelIntegrity === "ok") return <>等待人工裁决<small>{rule}面板完整性检查已通过，其余条件要逐项核对。</small></>;
  return <>还不能<small>{rule}面板完整性{panelIntegrity === "unknown" ? "未知" : "没有通过"}。</small></>;
}

function BlindTestPanel({ data }: { data: BlindTest | Unknown }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="blind-test-title">
      <header className="atlas-surface-header"><h3 id="blind-test-title">盲测</h3>{data.status === "ready" ? <small>{chinaTime(data.recordedAt)}</small> : null}</header>
      <div className="atlas-surface-body">
        {data.status === "unknown" ? <p>未知：{data.reason}。</p> : null}
        <dl className="atlas-facts">
          {data.status === "ready" ? <>
            <Fact label="有效交易日">{count(data.validDays, "天")}<small>协议要求 {count(data.requiredDays, "天")}，共登记 {count(data.recordedDays, "天")}</small></Fact>
            <Fact label="最后有效日">{data.lastValidDate ?? "没有"}</Fact>
            <Fact label="首次揭盲">{firstRead(data.firstRead)}</Fact>
            <Fact label="账本">{verdict(data.ledgerChainValid, "哈希链完整", "哈希链断开")}<small>{count(data.ledgerRecords, "条记录")}</small></Fact>
            <Fact label="打分一致性">{verdict(data.scoringCertificatePasses, "证书通过", "证书没有通过")}</Fact>
            <Fact label="非例行访问">{data.nonRoutineAccesses === null ? "没有审计" : `${data.nonRoutineAccesses} 次`}</Fact>
          </> : null}
          <Fact label="记录"><code>{data.sourcePath}</code></Fact>
        </dl>
      </div>
    </section>
  );
}

function DatasetPanel({ data }: { data: ResearchDataset | Unknown }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="dataset-title">
      <header className="atlas-surface-header"><h3 id="dataset-title">研究数据</h3>{data.status === "ready" ? <small>签发于 {chinaTime(data.generatedAt)?.slice(0, 10) ?? "未知日期"}</small> : null}</header>
      <div className="atlas-surface-body">
        {data.status === "unknown" ? <p>未知：{data.reason}。</p> : null}
        <dl className="atlas-facts">
          {data.status === "ready" ? <>
            <Fact label="训练">{data.trainingPermitted ? "可以" : "不可以"}<small>{data.failedChecks.length ? `${data.checks} 项检查中 ${data.failedChecks.length} 项没有通过：${data.failedChecks.join("、")}` : `${data.checks} 项结构检查全部通过`}</small></Fact>
            <Fact label="正式研究结论">{data.researchClaimsPermitted ? "可以" : "不可以"}{data.stUncoveredExchanges?.length ? <small>{data.stUncoveredExchanges.map((code) => EXCHANGES[code] ?? code).join("、")}没有带日期的 ST 证据</small> : null}</Fact>
            <Fact label="范围">{count(data.symbols, "只股票")}<small>{data.dateRange ? `${data.dateRange[0]} 至 ${data.dateRange[1]}` : "日期未记录"}，{count(data.rows, "行")}</small></Fact>
          </> : null}
          <Fact label="证书"><code>{data.sourcePath}</code></Fact>
        </dl>
      </div>
    </section>
  );
}

/** What still stands between this system and live trading. */
export function GovernancePage(): JSX.Element {
  const readiness = useApi<{ cards: ReadinessCard[] }>(["production-readiness"], "/governance/production-readiness");
  const evidence = useApi<GovernanceStatus>(["governance"], "/governance/status");
  const cards = readiness.data?.data?.cards;
  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader eyebrow="实盘" title="上线条件" description="每一项都要有自己的运行证据。缺少证据按不满足处理。" />
      <div className="atlas-split">
        <section className="atlas-surface">
          {cards?.length ? <ReadinessTable cards={cards} />
            : <StateView state={readiness.isPending ? "loading" : "error"} title={readiness.isPending ? undefined : "读不到上线条件"} detail={readiness.isPending ? "正在读取上线条件。" : `${readiness.error?.message ?? "接口没有返回内容"}。读不到不代表满足。`} />}
        </section>
        <aside className="atlas-stack" aria-label="支撑证据">
          {evidence.data?.data ? <><BlindTestPanel data={evidence.data.data.blindTest} /><DatasetPanel data={evidence.data.data.dataset} /></>
            : <StateView state={evidence.isPending ? "loading" : "error"} title={evidence.isPending ? undefined : "读不到盲测和数据证据"} detail={evidence.error?.message ?? "正在读取证据。"} />}
        </aside>
      </div>
    </div>
  );
}
