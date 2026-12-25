import type { ReactNode } from "react";
import { useRegister } from "../../api/register";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { beijingTime, chinaTime, formatNumber } from "../../utils/format";
import { DataTable } from "../workbench/DataTable";
import { WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { Fact, Path } from "../workbench/parts";
import { StateIcon } from "../operations/StateIcon";
import { firstReadLine, recordState, whyNotCounted, type BlindTest, type Condition, type GovernanceStatus, type ResearchDataset, type Unknown } from "./blindTest";
import { readinessNext, readinessName, readinessReason, readinessSource, readinessState, worstFirst, type ReadinessCard } from "./readiness";
import { gap, locale, t, tx } from "../../i18n";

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
    <DataTable
      label={t("上线条件")} rows={worstFirst(cards)} rowKey={({ key }) => key}
      columns={[
        { header: t("条件"), cell: readinessName },
        { header: t("状态"), short: true, cell: (card) => { const { label, tone } = readinessState(card); return <span className="atlas-chip" data-tone={tone}>{label}</span>; } },
        { header: t("依据"), cell: (card) => { const source = readinessSource(card); return <><Reasons codes={card.reasons} />{source ? <small><Path>{source}</Path></small> : null}</>; } },
        { header: t("怎样才能满足"), cell: readinessNext },
      ]}
    />
  );
}

const CONDITION = {
  unmet: { label: t("没有满足"), tone: "danger" },
  unknown: { label: t("不知道"), tone: "warning" },
  met: { label: t("已满足"), tone: "success" },
} as const;
const OPEN_FIRST: Array<Condition["state"]> = ["unmet", "unknown", "met"];

/** Every registered condition, the open ones first. None left does not grant the first read. */
function FirstRead({ test }: { test: BlindTest }): JSX.Element {
  const { conditions, checkedAt } = test.firstRead;
  return (
    <section className="atlas-surface" id="first-read" aria-labelledby="first-read-title">
      <header className="atlas-surface-header"><h2 id="first-read-title">{t("揭盲的条件")}</h2><small>{checkedAt ? t("健康记录写于 {0}", beijingTime(checkedAt)) : t("没有健康记录")}</small></header>
      <div className="atlas-surface-body">
        <p><strong>{firstReadLine(conditions)}</strong>{gap}{t("揭盲只做一次：四个候选策略封存的结果第一次打开。")}</p>
        {conditions.some(({ state }) => state === "unknown") ? <p>{t("不知道的条件，由这个版本运行后的第一次健康检查核对。现在不能预告结果。")}</p> : null}
        <ul className="condition-list">
          {[...conditions].sort((left, right) => OPEN_FIRST.indexOf(left.state) - OPEN_FIRST.indexOf(right.state)).map((condition) => {
            const { label, tone } = CONDITION[condition.state];
            return <li key={condition.id} title={condition.raw ?? undefined}><span className="ops-state" data-tone={tone}><StateIcon tone={tone} />{label}</span><div>{condition.label}{condition.value ? <small>{condition.value}</small> : null}{condition.todo ? <small>{t("{0}：{1}", condition.who, condition.todo)}</small> : null}</div></li>;
          })}
        </ul>
        <p>{t("另有条件程序不核对：候选定义自冻结后没有变化，数据集与配置的哈希，揭盲的评估脚本（还没有写）。")}</p>
      </div>
    </section>
  );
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

/** The four frozen candidates in one line each; their results stay sealed. */
const CANDIDATES: Array<[string, string]> = [
  ["S1", t("两个冻结模型（短周期、中周期）的排名相加，买排名最前的股票。")],
  ["S2", t("三个冻结模型排名的中位数，逐日平滑，买入后至少持有 10 个交易日。")],
  ["S3", t("在 S2 的基础上，市场偏弱时更偏向波动小的股票。")],
  ["S4", t("在 S2 的基础上，再加一个学习出来的倾斜。只在揭盲时一次算出，所以不在每日记录里。")],
];

function BlindTestPanel({ data }: { data: BlindTest | Unknown }): JSX.Element {
  const missed = data.status === "ready" ? whyNotCounted(data) : null;
  const written = data.status === "ready" ? beijingTime(data.recordedAt) ?? t("未知时间") : null;
  return (
    <section className="atlas-surface" aria-labelledby="blind-test-title">
      <header className="atlas-surface-header"><h2 id="blind-test-title">{t("盲测")}</h2>{data.status === "ready" ? <small>{t("登记于 {0}", written)}</small> : null}</header>
      <div className="atlas-surface-body">
        {data.status === "unknown" ? <p>{t("未知：{0}。", data.reason)}</p> : null}
        <dl className="atlas-facts">
          {data.status === "ready" ? <>
            <Fact label={t("运行测试")}>{operatingTest(data.certificate)}</Fact>
            <Fact label={t("窗口内的交易日")}>{count(data.firstRead.sessions, t("天"))}<small>{t("从 {0} 起。揭盲要求至少 {1}，按这个数算；数据是否完整是另一个条件。", data.firstRead.since, count(data.firstRead.requiredSessions, t("天")))}</small></Fact>
            <Fact label={t("流水线全部正常的日子")}>{count(data.validDays, t("天"))}<small>{t("只用于运行测试，要求 {0}。不正常的日子仍然算在上面的天数里。共登记 {1}，最近一个正常日 {2}。", count(data.requiredDays, t("天")), count(data.recordedSessions, t("个交易日")), data.lastValidDate ?? t("没有"))}</small>{missed ? <small>{missed}</small> : null}</Fact>
            <Fact label={t("揭盲")}>{firstReadLine(data.firstRead.conditions)}</Fact>
            <Fact label={t("每日记录")}>{recordState(data.ledgerChainValid).label}<small>{t("截至 {0} 的 {1}", written?.slice(0, 10), count(data.ledgerRecords, t("条记录")))}</small></Fact>
            <Fact label={t("打分一致性")}>{verdict(data.scoringCertificatePasses, t("证书通过"), t("证书没有通过"))}</Fact>
            <Fact label={t("登记在案的提前读取")}>{accesses(data.nonRoutineAccesses, data.possibleAccesses)}</Fact>
          </> : null}
          <Fact label={t("记录")}><Path>{data.sourcePath}</Path>{data.status === "ready" ? <><br /><Path>{data.certificate.sourcePath}</Path></> : null}</Fact>
        </dl>
        <details className="blind-candidates">
          <summary>{t("四个候选策略是什么")}</summary>
          <dl className="atlas-facts">{CANDIDATES.map(([name, text]) => <Fact key={name} label={name}>{text}</Fact>)}</dl>
        </details>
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
            <Fact label={t("正式研究结论")}>{data.researchClaimsPermitted ? t("可以") : t("不可以")}{data.stUncoveredExchanges?.length ? <small>{t("{0}没有带日期的 ST 证据", new Intl.ListFormat(locale).format(data.stUncoveredExchanges.map((code) => EXCHANGES[code] ?? code)))}</small> : null}</Fact>
            <Fact label={t("范围")}>{count(data.symbols, t("只股票"))}<small>{t("{0}，{1}", data.dateRange ? t("{0} 至 {1}", data.dateRange[0], data.dateRange[1]) : t("日期未记录"), count(data.rows, t("行")))}</small></Fact>
          </> : null}
          <Fact label={t("证书")}><Path>{data.sourcePath}</Path></Fact>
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
          {data?.deviations ? <ul className="condition-list">{data.deviations.map((item) => <li key={item.id}><div>{item.title}<small>{item.note} <code>{item.id}</code></small></div></li>)}</ul> : <p>{missing}</p>}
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
      <WorkbenchHeader title={t("上线条件")} description={t("每一项都要有自己的运行证据。缺少证据按不满足处理。")} />
      <div className="atlas-split">
        <div className="atlas-stack">
          <section className="atlas-surface">
            {cards?.length ? <ReadinessTable cards={cards} />
              : <StateView state={readiness.isPending ? "loading" : "error"} title={readiness.isPending ? undefined : t("读不到上线条件")} detail={readiness.isPending ? t("正在读取上线条件。") : t("{0}。读不到不代表满足。", readiness.error?.message ?? t("接口没有返回内容"))} />}
          </section>
          {evidence.data?.data?.blindTest.status === "ready" ? <FirstRead test={evidence.data.data.blindTest} /> : null}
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
