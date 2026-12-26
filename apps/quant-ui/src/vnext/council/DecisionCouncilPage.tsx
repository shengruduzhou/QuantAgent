import { useMemo, useState } from "react";
import { ArrowRight, Gavel } from "@phosphor-icons/react";
import { Link, useNavigate } from "react-router-dom";
import type { CouncilFinding, CouncilReview, CouncilRole, CouncilRoster, FusionSearch, JudgedRun, StandingFields } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { beijingTime, chinaTime } from "../../utils/format";
import { toRun } from "../research/chosen";
import { Chosen, ResultTable, useSubject } from "../research/ResultTable";
import { WithdrawnNotice, WithdrawnToggle, countByStanding } from "../research/standing";
import type { Column } from "../workbench/DataTable";
import { ActionableState, TruthNotice, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { Fact, Path } from "../workbench/parts";
import { OverrideForm } from "./OverrideForm";
import { Roster, Thresholds } from "./Roster";
import { DECISION, PHASES, VERDICT, contractIssue, effectiveVerdict } from "./protocol";
import { t, tx } from "../../i18n";

interface Subject extends StandingFields {
  id: string;
  kind: "strategy_run" | "fusion_run";
  name: string;
  at: string | null;
  result: string;
}

const COLUMNS: Array<Column<Subject>> = [
  { header: t("类型"), minor: true, cell: ({ kind }) => (kind === "strategy_run" ? t("策略运行") : t("因子融合")) },
  { header: t("北京时间"), short: true, cell: ({ at }) => chinaTime(at) ?? t("未知") },
  { header: t("运行结果"), cell: ({ result }) => result },
];

function asSubjects(runs: JudgedRun[], searches: FusionSearch[]): Subject[] {
  return [
    ...runs.map((run) => ({ ...run, id: run.runId, kind: "strategy_run" as const, name: run.strategyName, at: run.createdAt, result: run.conclusion.headline })),
    ...searches.map((search) => ({
      ...search, kind: "fusion_run" as const, name: search.id, at: search.generatedAt,
      result: search.headline,
    })),
  ];
}

function RoleRow({ role, finding, review }: { role: CouncilRole; finding: CouncilFinding; review: CouncilReview }): JSX.Element {
  const [open, setOpen] = useState(false);
  const verdict = VERDICT[effectiveVerdict(finding)];
  const { override } = finding;
  return (
    <li className="council-role">
      <div><strong>{role.label}</strong><small>{role.domain}</small></div>
      <span className="atlas-chip" data-tone={verdict.tone}>{verdict.label}</span>
      <div>
        <strong>{finding.headline}</strong>
        {finding.detail ? <p>{finding.detail}</p> : null}
        {finding.nextAction ? <p>{t("下一步：{0}", finding.nextAction)}</p> : null}
        {override ? <p>{tx("{0}{1}，{2}：{3}", <strong>{t("人工改判：{0} → {1}", VERDICT[override.replacedVerdict].label, VERDICT[override.verdict].label)}</strong>, override.author, beijingTime(override.recordedAt), override.reason)}</p> : null}
      </div>
      <button type="button" className="atlas-action" aria-expanded={open} aria-label={t("{0}{1}的依据", open ? t("收起") : "", role.label)} onClick={() => setOpen(!open)}>{open ? t("收起") : t("依据")}</button>
      {open ? (
        <div className="council-evidence">
          <dl className="atlas-facts" data-labels="wide">
            {Object.entries(finding.evidence).map(([key, value]) => (
              <div key={key}><dt><Path>{key}</Path></dt><dd><code>{value === null || value === undefined ? t("没有记录") : typeof value === "object" ? JSON.stringify(value) : String(value)}</code></dd></div>
            ))}
            <Fact label={t("可以否决")}>{role.vetoScope}</Fact>
          </dl>
          <OverrideForm review={review} finding={finding} />
        </div>
      ) : null}
    </li>
  );
}

function Decision({ subject, review }: { subject: Subject; review: CouncilReview }): JSX.Element {
  const state = DECISION[review.decision.state];
  const label = (roleId: string): string => review.roles.find((role) => role.id === roleId)?.label ?? roleId;
  return (
    <aside className="atlas-stack">
      <section className="atlas-surface" data-rail={state.tone === "danger" ? "danger" : undefined} aria-label={t("议事会结论")}>
        <header className="atlas-surface-header"><h2>{t("议事会结论")}</h2><span className="atlas-chip" data-tone={state.tone}>{state.label}</span></header>
        <div className="atlas-surface-body">
          <p>{review.decision.summary}{review.decision.eligibleForHumanGate ? "" : t("。可以继续研究，不能晋级。")}</p>
          <dl className="atlas-facts">
            {review.subject.candidateLabel ? <Fact label={t("审查候选")}>{review.subject.candidateLabel}</Fact> : null}
            <Fact label={t("实盘")}>{tx("禁用{0}", <small>{t("议事会没有授予实盘资格的权限。")}</small>)}</Fact>
            <Fact label={t("产物")}>{review.subject.path ? <Path>{review.subject.path}</Path> : t("没有记录")}</Fact>
            <Fact label={t("协议")}>{tx("第 {0} 版{1}", review.protocolVersion, <small><code>{review.policyFingerprint.slice(0, 12)}</code></small>)}</Fact>
          </dl>
          <Link className="ops-link" to={subject.kind === "strategy_run" ? toRun(subject.id) : `/fusion?run=${subject.id}`}>{tx("打开这次运行 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>
          <details>
            <summary>{t("晋级标准")}</summary>
            <Thresholds values={review.thresholds} />
          </details>
        </div>
      </section>
      {review.overrides.length ? (
        <section className="atlas-surface" aria-label={t("改判记录")}>
          <header className="atlas-surface-header"><h2>{t("改判记录")}</h2><small>{t("{0} 条，不能删除", review.overrides.length)}</small></header>
          <div className="atlas-surface-body">
            <dl className="atlas-facts">
              {[...review.overrides].reverse().map((item) => (
                <Fact key={`${item.recordedAt}-${item.roleId}`} label={label(item.roleId)}>{tx("改判为{0}{1}{2}", VERDICT[item.verdict].label, item.effective ? "" : t("（已失效）"), <small>{t("{0}，{1}：{2}", item.author, beijingTime(item.recordedAt), item.reason)}</small>)}</Fact>
              ))}
            </dl>
          </div>
        </section>
      ) : null}
    </aside>
  );
}

function Review({ subject }: { subject: Subject }): JSX.Element {
  const roster = useApi<CouncilRoster>(["council-roster"], "/council/roster");
  const query = useApi<CouncilReview>(["council-review", subject.id], `/council/review/${subject.kind === "strategy_run" ? "run" : "fusion"}/${subject.id}`);
  const review = query.data?.data;
  const error = roster.error ?? query.error;
  if (error) return <StateView state="error" title={t("读不到审查结果")} detail={error.message} />;
  if (!review || !roster.data) return <StateView state="loading" detail={t("正在审查。")} />;
  const issue = contractIssue(roster.data.data, review);
  if (issue) return <StateView state="error" title={t("这份裁决不能使用")} detail={issue} />;
  return (
    <div className="atlas-split">
      <Decision subject={subject} review={review} />
      <div className="atlas-stack">
        {PHASES.map((phase) => (
          <section className="atlas-surface" key={phase.label} aria-label={phase.label}>
            <header className="atlas-surface-header"><h2>{phase.label}</h2></header>
            <ul className="council-roles">
              {phase.roleIds.map((roleId) => {
                const role = review.roles.find((item) => item.id === roleId);
                const finding = review.findings.find((item) => item.roleId === roleId);
                return role && finding ? <RoleRow key={finding.findingHash + roleId} role={role} finding={finding} review={review} /> : null;
              })}
            </ul>
          </section>
        ))}
      </div>
    </div>
  );
}

export function DecisionCouncilPage(): JSX.Element {
  const navigate = useNavigate();
  const runs = useApi<JudgedRun[]>(["strategy-runs"], "/strategies/runs");
  const searches = useApi<FusionSearch[]>(["fusion-runs"], "/fusion/runs");
  const subjects = useMemo(() => (runs.data && searches.data ? asSubjects(runs.data.data, searches.data.data) : undefined), [runs.data, searches.data]);
  const { subject, listed, missing, select, showWithdrawn, setShowWithdrawn } = useSubject(subjects, ["run"]);
  const withdrawn = countByStanding(subjects ?? []).withdrawn;
  const error = runs.error ?? searches.error;

  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader
        title={t("决策议事会")}
        description={t("11 个智能体各审一项。证据不足不算通过，一票否决就不能晋级。")}
        actions={<WithdrawnToggle count={withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />}
      />
      {missing ? <TruthNotice tone="warning">{t("链接指定的运行 {0} 不存在。{1}", missing, subject ? t("下面是 {0}。", subject.name) : "")}</TruthNotice> : null}
      {error ? <StateView state="error" title={t("读不到审查对象")} detail={error.message} />
        : !subjects ? <StateView state="loading" detail={t("正在读取运行记录。")} />
          : !subject ? (
            <>
              <ActionableState
                icon={Gavel}
                title={withdrawn ? t("没有可以审查的结果") : t("还没有可以审查的结果")}
                detail={withdrawn ? t("现有 {0} 次运行全部作废，不能晋级。", withdrawn) : t("策略运行或因子融合搜索完成后，会出现在这里。")}
                primary={{ label: t("打开策略实验室"), onClick: () => navigate("/strategy") }}
              />
              <Roster />
            </>
          ) : (
            <>
              <section className="atlas-surface" aria-label={t("审查对象")}>
                <ResultTable label={t("审查对象")} results={listed} columns={COLUMNS} name={(item) => item.name} subjectId={subject.id} onSelect={select} />
              </section>
              <Chosen>
                <WithdrawnNotice result={subject} />
                <Review key={subject.id} subject={subject} />
              </Chosen>
            </>
          )}
    </div>
  );
}
