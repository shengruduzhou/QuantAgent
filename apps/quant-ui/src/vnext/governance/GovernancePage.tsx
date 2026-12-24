import type { ReactNode } from "react";
import { useRegister } from "../../api/register";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatNumber } from "../../utils/format";
import { WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { Fact, ScrollTable } from "../workbench/parts";
import { readinessName, readinessReason, readinessSource, readinessState, worstFirst, type ReadinessCard } from "./readiness";
import { t, tx } from "../../i18n";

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

const EXCHANGES: Record<string, string> = { SH: t("沪市"), SZ: t("深市"), BJ: t("北交所") };

/** Every decision scripts/shadow_day_registry.py writes; null means the test stands. */
const NOT_READY: Record<string, string | null> = {
  FROZEN_BLIND_PAPER_ACTIVE: null,
  FROZEN_BLIND_PAPER_NOT_READY_LEDGER: t("账本哈希链断开"),
  FROZEN_BLIND_PAPER_NOT_READY_DATA: t("打分一致性证书没有通过"),
  FROZEN_BLIND_PAPER_NOT_READY_DAYS: t("有效交易日不够"),
};

const count = (value: number | null, unit: string): string => (value === null ? t("未记录") : `${formatNumber(value, 0)} ${unit}`);
const verdict = (value: boolean | null, yes: string, no: string): string => (value === null ? t("未记录") : value ? yes : no);

function Reasons({ codes }: { codes: string[] }): JSX.Element | null {
  if (!codes.length) return null;
  if (codes.length === 1) return <>{readinessReason(codes[0])}</>;
  return (
    <details>
      <summary>{t("{0} 项要求没有满足", codes.length)}</summary>
      <ul className="reason-list">{codes.map((code) => <li key={code}>{readinessReason(code)}</li>)}</ul>
    </details>
  );
}

function ReadinessTable({ cards }: { cards: ReadinessCard[] }): JSX.Element {
  return (
    <ScrollTable label={t("上线条件")}>
      <thead><tr><th scope="col">{t("条件")}</th><th scope="col">{t("状态")}</th><th scope="col">{t("依据")}</th></tr></thead>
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
  const rule = t("要求至少 {0} 个交易日，且数据完整。", requiredSessions ?? t("未记录的"));
  // The chain is checked again after the health record, so it can be broken there and not here.
  const chain = ledgerChainValid === false ? [{ text: t("账本哈希链断开"), raw: "ledger_chain_valid: false" }] : [];
  const open = [...(refusals ?? []), ...chain].filter((row, index, all) => all.findIndex((other) => other.text === row.text) === index);
  if (open.length) {
    return (
      <>{tx("还不能{0}", <small>{t("{0}{1}检查，{2}", rule, chinaTime(checkedAt) ?? t("未知时间"), refusals ? t("差 {0} 个条件：", open.length) : t("其余条件未知："))}</small>)}
        <ul className="reason-list">{open.map((row) => <li key={row.raw} title={row.raw}>{row.text}</li>)}</ul></>
    );
  }
  if (refusals === null) return <>{tx("未知{0}", <small>{t("{0}没有当天的健康检查记录，不知道还差哪些条件。", rule)}</small>)}</>;
  return <>{tx("等待人工裁决{0}", <small>{t("{0}文件能证明的条件都已满足。其余条件由人核对，读取之前先登记。", rule)}</small>)}</>;
}

function operatingTest({ dates, decision, reason }: BlindTest["certificate"]): JSX.Element {
  if (decision === null || !(decision in NOT_READY)) {
    return <><span className="atlas-chip" data-tone="warning">{t("没有测量")}</span><small>{reason ?? <>{tx("不认识证书的结论 {0}", <code>{decision}</code>)}</>}</small></>;
  }
  const problem = NOT_READY[decision];
  if (problem) return <><span className="atlas-chip" data-tone="danger">{t("不成立")}</span><small>{problem}</small></>;
  return <>{tx("通过{0}", <small>{t("{0}，不说明现在运行正常", dates?.length ? t("依据 {0} 至 {1} 的 {2} 个有效日", dates[0], dates[dates.length - 1], dates.length) : t("证书没有写依据哪几天"))}</small>)}</>;
}

function accesses(certain: number | null, possible: number | null): ReactNode {
  if (certain === null) return t("没有审计");
  if (possible) return <>{certain ? t("至少 {0} 次", certain) : t("可能有 {0} 次", possible)}<small>{t("账本有 {0} 行读不出来，其中可能有提前揭盲的记录", possible)}</small></>;
  return <>{tx("登记了 {0} 次{1}", certain, <small>{t("读取密钥或密文不会自动留下记录，所以这不能证明没人看过")}</small>)}</>;
}

function BlindTestPanel({ data }: { data: BlindTest | Unknown }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="blind-test-title">
      <header className="atlas-surface-header"><h2 id="blind-test-title">{t("盲测")}</h2>{data.status === "ready" ? <small>{chinaTime(data.recordedAt)}</small> : null}</header>
      <div className="atlas-surface-body">
        {data.status === "unknown" ? <p>{t("未知：{0}。", data.reason)}</p> : null}
        <dl className="atlas-facts">
          {data.status === "ready" ? <>
            <Fact label={t("运行测试")}>{operatingTest(data.certificate)}</Fact>
            <Fact label={t("有效交易日")}>{count(data.validDays, t("天"))}<small>{t("协议要求 {0}，共登记 {1}", count(data.requiredDays, t("天")), count(data.recordedDays, t("天")))}</small></Fact>
            <Fact label={t("最后有效日")}>{data.lastValidDate ?? t("没有")}</Fact>
            <Fact label={t("首次揭盲")}>{firstRead(data)}</Fact>
            <Fact label={t("账本")}>{verdict(data.ledgerChainValid, t("哈希链完整"), t("哈希链断开"))}<small>{count(data.ledgerRecords, t("条记录"))}</small></Fact>
            <Fact label={t("打分一致性")}>{verdict(data.scoringCertificatePasses, t("证书通过"), t("证书没有通过"))}</Fact>
            <Fact label={t("非例行访问")}>{accesses(data.nonRoutineAccesses, data.possibleAccesses)}</Fact>
          </> : null}
          <Fact label={t("记录")}><code>{data.sourcePath}</code>{data.status === "ready" ? <><br /><code>{data.certificate.sourcePath}</code></> : null}</Fact>
        </dl>
      </div>
    </section>
  );
}

function DatasetPanel({ data }: { data: ResearchDataset | Unknown }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="dataset-title">
      <header className="atlas-surface-header"><h2 id="dataset-title">{t("研究数据")}</h2>{data.status === "ready" ? <small>{t("签发于 {0}", chinaTime(data.generatedAt)?.slice(0, 10) ?? t("未知日期"))}</small> : null}</header>
      <div className="atlas-surface-body">
        {data.status === "unknown" ? <p>{t("未知：{0}。", data.reason)}</p> : null}
        <dl className="atlas-facts">
          {data.status === "ready" ? <>
            <Fact label={t("训练")}>{data.trainingPermitted ? t("可以") : t("不可以")}<small>{data.failedChecks.length ? t("{0} 项检查中 {1} 项没有通过：{2}", data.checks, data.failedChecks.length, data.failedChecks.join(t("、"))) : t("{0} 项结构检查全部通过", data.checks)}</small></Fact>
            <Fact label={t("正式研究结论")}>{data.researchClaimsPermitted ? t("可以") : t("不可以")}{data.stUncoveredExchanges?.length ? <small>{t("{0}没有带日期的 ST 证据", data.stUncoveredExchanges.map((code) => EXCHANGES[code] ?? code).join(t("、")))}</small> : null}</Fact>
            <Fact label={t("范围")}>{count(data.symbols, t("只股票"))}<small>{t("{0}，{1}", data.dateRange ? t("{0} 至 {1}", data.dateRange[0], data.dateRange[1]) : t("日期未记录"), count(data.rows, t("行")))}</small></Fact>
          </> : null}
          <Fact label={t("证书")}><code>{data.sourcePath}</code></Fact>
        </dl>
      </div>
    </section>
  );
}

/** Where the blinded test departs from what was frozen, and what the owner settled. */
function RegisterPanels(): JSX.Element {
  const register = useRegister();
  const data = register.data?.data;
  const missing = register.isPending ? t("正在读取。") : t("读不到登记，不代表没有。");
  return (
    <>
      <section className="atlas-surface" aria-labelledby="deviations-title">
        <header className="atlas-surface-header"><h2 id="deviations-title">{t("盲测的偏离")}</h2><small>{t("在看到任何业绩之前登记")}</small></header>
        <div className="atlas-surface-body">
          {data?.deviations ? <dl className="atlas-facts">{data.deviations.map((item) => <Fact key={item.id} label={item.id}>{item.title}{item.note ? <small>{item.note}</small> : null}</Fact>)}</dl> : <p>{missing}</p>}
        </div>
      </section>
      <section className="atlas-surface" aria-labelledby="answers-title">
        <header className="atlas-surface-header"><h2 id="answers-title">{t("你已经决定的事")}</h2></header>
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
      <WorkbenchHeader eyebrow={t("实盘")} title={t("上线条件")} description={t("每一项都要有自己的运行证据。缺少证据按不满足处理。")} />
      <div className="atlas-split">
        <div className="atlas-stack">
          <section className="atlas-surface">
            {cards?.length ? <ReadinessTable cards={cards} />
              : <StateView state={readiness.isPending ? "loading" : "error"} title={readiness.isPending ? undefined : t("读不到上线条件")} detail={readiness.isPending ? t("正在读取上线条件。") : t("{0}。读不到不代表满足。", readiness.error?.message ?? t("接口没有返回内容"))} />}
          </section>
          <RegisterPanels />
        </div>
        <aside className="atlas-stack" aria-label={t("支撑证据")}>
          {evidence.data?.data ? <><BlindTestPanel data={evidence.data.data.blindTest} /><DatasetPanel data={evidence.data.data.dataset} /></>
            : <StateView state={evidence.isPending ? "loading" : "error"} title={evidence.isPending ? undefined : t("读不到盲测和数据证据")} detail={evidence.error?.message ?? t("正在读取证据。")} />}
        </aside>
      </div>
    </div>
  );
}
