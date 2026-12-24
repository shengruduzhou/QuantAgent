import type { ReactNode } from "react";
import { useRegister } from "../../api/register";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatNumber } from "../../utils/format";
import { WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { Fact, ScrollTable } from "../workbench/parts";
import { readinessName, readinessReason, readinessSource, readinessState, worstFirst, type ReadinessCard } from "./readiness";

interface Unknown { status: "unknown"; reason: string; sourcePath: string }

interface BlindTest {
  status: "ready";
  recordedAt: string | null;
  /** The seven-day operating test. `decision` is null when there is no usable one, and `reason` says why. */
  certificate: { decision: string | null; reason: string | null; dates: string[] | null; sourcePath: string };
  validDays: number | null;
  requiredDays: number | null;
  recordedDays: number | null;
  lastValidDate: string | null;
  ledgerChainValid: boolean | null;
  ledgerRecords: number | null;
  scoringCertificatePasses: boolean | null;
  /** null when the record carries no access audit; that is not "0 accesses". */
  nonRoutineAccesses: number | null;
  /** Ledger lines nobody can read: any of them may have recorded an early unblinding. */
  possibleAccesses: number | null;
  /** `refusals` is null when no current health record says which conditions are open. */
  firstRead: { requiredSessions: number | null; refusals: Array<{ text: string; raw: string }> | null; checkedAt: string | null; sourcePath: string };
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

/** Every decision scripts/shadow_day_registry.py writes; null means the test stands. */
const NOT_READY: Record<string, string | null> = {
  FROZEN_BLIND_PAPER_ACTIVE: null,
  FROZEN_BLIND_PAPER_NOT_READY_LEDGER: "账本哈希链断开",
  FROZEN_BLIND_PAPER_NOT_READY_DATA: "打分一致性证书没有通过",
  FROZEN_BLIND_PAPER_NOT_READY_DAYS: "有效交易日不够",
};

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
    <ScrollTable label="上线条件">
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
    </ScrollTable>
  );
}

function firstRead({ firstRead: { refusals, requiredSessions, checkedAt }, ledgerChainValid }: BlindTest): JSX.Element {
  const rule = `要求至少 ${requiredSessions ?? "未记录的"} 个交易日，且数据完整。`;
  // The chain is checked again after the health record, so it can be broken there and not here.
  const chain = ledgerChainValid === false ? [{ text: "账本哈希链断开", raw: "ledger_chain_valid: false" }] : [];
  const open = [...(refusals ?? []), ...chain].filter((row, index, all) => all.findIndex((other) => other.text === row.text) === index);
  if (open.length) {
    return (
      <>还不能<small>{rule}{chinaTime(checkedAt) ?? "未知时间"}检查，{refusals ? `差 ${open.length} 个条件：` : "其余条件未知："}</small>
        <ul className="reason-list">{open.map((row) => <li key={row.raw} title={row.raw}>{row.text}</li>)}</ul></>
    );
  }
  if (refusals === null) return <>未知<small>{rule}没有当天的健康检查记录，不知道还差哪些条件。</small></>;
  return <>等待人工裁决<small>{rule}文件能证明的条件都已满足。其余条件由人核对，读取之前先登记。</small></>;
}

function operatingTest({ dates, decision, reason }: BlindTest["certificate"]): JSX.Element {
  if (decision === null || !(decision in NOT_READY)) {
    return <><span className="atlas-chip" data-tone="warning">没有测量</span><small>{reason ?? <>不认识证书的结论 <code>{decision}</code></>}</small></>;
  }
  const problem = NOT_READY[decision];
  if (problem) return <><span className="atlas-chip" data-tone="danger">不成立</span><small>{problem}</small></>;
  return <>通过<small>{dates?.length ? `依据 ${dates[0]} 至 ${dates[dates.length - 1]} 的 ${dates.length} 个有效日` : "证书没有写依据哪几天"}，不说明现在运行正常</small></>;
}

function accesses(certain: number | null, possible: number | null): ReactNode {
  if (certain === null) return "没有审计";
  if (possible) return <>{certain ? `至少 ${certain} 次` : `可能有 ${possible} 次`}<small>账本有 {possible} 行读不出来，其中可能有提前揭盲的记录</small></>;
  return <>登记了 {certain} 次<small>读取密钥或密文不会自动留下记录，所以这不能证明没人看过</small></>;
}

function BlindTestPanel({ data }: { data: BlindTest | Unknown }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="blind-test-title">
      <header className="atlas-surface-header"><h2 id="blind-test-title">盲测</h2>{data.status === "ready" ? <small>{chinaTime(data.recordedAt)}</small> : null}</header>
      <div className="atlas-surface-body">
        {data.status === "unknown" ? <p>未知：{data.reason}。</p> : null}
        <dl className="atlas-facts">
          {data.status === "ready" ? <>
            <Fact label="运行测试">{operatingTest(data.certificate)}</Fact>
            <Fact label="有效交易日">{count(data.validDays, "天")}<small>协议要求 {count(data.requiredDays, "天")}，共登记 {count(data.recordedDays, "天")}</small></Fact>
            <Fact label="最后有效日">{data.lastValidDate ?? "没有"}</Fact>
            <Fact label="首次揭盲">{firstRead(data)}</Fact>
            <Fact label="账本">{verdict(data.ledgerChainValid, "哈希链完整", "哈希链断开")}<small>{count(data.ledgerRecords, "条记录")}</small></Fact>
            <Fact label="打分一致性">{verdict(data.scoringCertificatePasses, "证书通过", "证书没有通过")}</Fact>
            <Fact label="非例行访问">{accesses(data.nonRoutineAccesses, data.possibleAccesses)}</Fact>
          </> : null}
          <Fact label="记录"><code>{data.sourcePath}</code>{data.status === "ready" ? <><br /><code>{data.certificate.sourcePath}</code></> : null}</Fact>
        </dl>
      </div>
    </section>
  );
}

function DatasetPanel({ data }: { data: ResearchDataset | Unknown }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="dataset-title">
      <header className="atlas-surface-header"><h2 id="dataset-title">研究数据</h2>{data.status === "ready" ? <small>签发于 {chinaTime(data.generatedAt)?.slice(0, 10) ?? "未知日期"}</small> : null}</header>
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

/** Where the blinded test departs from what was frozen, and what the owner settled. */
function RegisterPanels(): JSX.Element {
  const register = useRegister();
  const data = register.data?.data;
  const missing = register.isPending ? "正在读取。" : "读不到登记，不代表没有。";
  return (
    <>
      <section className="atlas-surface" aria-labelledby="deviations-title">
        <header className="atlas-surface-header"><h2 id="deviations-title">盲测的偏离</h2><small>在看到任何业绩之前登记</small></header>
        <div className="atlas-surface-body">
          {data?.deviations ? <dl className="atlas-facts">{data.deviations.map((item) => <Fact key={item.id} label={item.id}>{item.title}{item.note ? <small>{item.note}</small> : null}</Fact>)}</dl> : <p>{missing}</p>}
        </div>
      </section>
      <section className="atlas-surface" aria-labelledby="answers-title">
        <header className="atlas-surface-header"><h2 id="answers-title">你已经决定的事</h2></header>
        <div className="atlas-surface-body">
          {data?.decisions ? <dl className="atlas-facts">{data.decisions.answered.map((item) => <Fact key={item.id} label={item.answered ?? ""}>{item.question}<small>{item.answer}</small></Fact>)}</dl> : <p>{missing}</p>}
        </div>
      </section>
    </>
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
        <div className="atlas-stack">
          <section className="atlas-surface">
            {cards?.length ? <ReadinessTable cards={cards} />
              : <StateView state={readiness.isPending ? "loading" : "error"} title={readiness.isPending ? undefined : "读不到上线条件"} detail={readiness.isPending ? "正在读取上线条件。" : `${readiness.error?.message ?? "接口没有返回内容"}。读不到不代表满足。`} />}
          </section>
          <RegisterPanels />
        </div>
        <aside className="atlas-stack" aria-label="支撑证据">
          {evidence.data?.data ? <><BlindTestPanel data={evidence.data.data.blindTest} /><DatasetPanel data={evidence.data.data.dataset} /></>
            : <StateView state={evidence.isPending ? "loading" : "error"} title={evidence.isPending ? undefined : "读不到盲测和数据证据"} detail={evidence.error?.message ?? "正在读取证据。"} />}
        </aside>
      </div>
    </div>
  );
}
