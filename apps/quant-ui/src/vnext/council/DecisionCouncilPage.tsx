import { useMemo, useState } from "react";
import { ArrowRight, Gavel } from "@phosphor-icons/react";
import { Link, useNavigate } from "react-router-dom";
import type { CouncilFinding, CouncilReview, CouncilRole, CouncilRoster, FusionRunSummary, JudgedRun, StandingFields } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime } from "../../utils/format";
import { ResultTable, useSubject, type ResultColumn } from "../research/ResultTable";
import { WithdrawnNotice, WithdrawnToggle, countByStanding } from "../research/standing";
import { ActionableState, TruthNotice, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { Fact } from "../workbench/parts";
import { OverrideForm } from "./OverrideForm";
import { DECISION, PHASES, THRESHOLDS, VERDICT, contractIssue, effectiveVerdict } from "./protocol";

interface Subject extends StandingFields {
  id: string;
  kind: "strategy_run" | "fusion_run";
  name: string;
  at: string | null;
  result: string;
}

const COLUMNS: ResultColumn<Subject>[] = [
  { header: "类型", cell: ({ kind }) => (kind === "strategy_run" ? "策略运行" : "因子融合") },
  { header: "时间", cell: ({ at }) => chinaTime(at) ?? "未知" },
  { header: "运行结果", cell: ({ result }) => result },
];

function asSubjects(runs: JudgedRun[], searches: FusionRunSummary[]): Subject[] {
  return [
    ...runs.map((run) => ({ ...run, id: run.runId, kind: "strategy_run" as const, name: run.strategyName, at: run.createdAt, result: run.conclusion.headline })),
    ...searches.map((search) => ({
      id: search.id, kind: "fusion_run" as const, name: search.name, at: search.generatedAt, standing: "unverified" as const, standingReasons: [],
      result: `${search.nTrials ?? "未记录"} 次试验，${search.frontierSize} 个前沿候选`,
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
        {finding.nextAction && finding.nextAction !== "无" ? <p>下一步：{finding.nextAction}</p> : null}
        {override ? <p><strong>人工改判：{VERDICT[override.replacedVerdict].label} → {VERDICT[override.verdict].label}</strong>{override.author}，{chinaTime(override.recordedAt)}：{override.reason}</p> : null}
      </div>
      <button type="button" className="atlas-action" aria-expanded={open} aria-label={`${role.label}的依据`} onClick={() => setOpen(!open)}>{open ? "收起" : "依据"}</button>
      {open ? (
        <div className="council-evidence">
          <dl className="atlas-facts" data-labels="wide">
            {Object.entries(finding.evidence).map(([key, value]) => (
              <div key={key}><dt><code>{key}</code></dt><dd><code>{value === null || value === undefined ? "没有记录" : typeof value === "object" ? JSON.stringify(value) : String(value)}</code></dd></div>
            ))}
            <Fact label="可以否决">{role.vetoScope}</Fact>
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
      <section className="atlas-surface" data-rail={state.tone === "danger" ? "danger" : undefined} aria-label="议事会结论">
        <header className="atlas-surface-header"><h3>议事会结论</h3><span className="atlas-chip" data-tone={state.tone}>{state.label}</span></header>
        <div className="atlas-surface-body">
          <p>{review.decision.summary}{review.decision.eligibleForHumanGate ? "" : "。可以继续研究，不能晋级。"}</p>
          <dl className="atlas-facts">
            {review.subject.candidateLabel ? <Fact label="审查候选">{review.subject.candidateLabel}</Fact> : null}
            <Fact label="实盘">禁用<small>议事会没有授予实盘资格的权限。</small></Fact>
            <Fact label="产物"><code>{review.subject.path}</code></Fact>
            <Fact label="协议">第 {review.protocolVersion} 版<small><code>{review.policyFingerprint.slice(0, 12)}</code></small></Fact>
          </dl>
          <Link className="ops-link" to={subject.kind === "strategy_run" ? `/runs?run=${subject.id}` : `/fusion?run=${subject.id}`}>打开这次运行 <ArrowRight size={12} aria-hidden="true" /></Link>
          <details>
            <summary>晋级标准</summary>
            <dl className="atlas-facts" data-labels="wide">{Object.entries(review.thresholds).map(([key, value]) => <Fact key={key} label={THRESHOLDS[key] ?? key}>{value}</Fact>)}</dl>
          </details>
        </div>
      </section>
      <section className="atlas-surface" aria-label="改判记录">
        <header className="atlas-surface-header"><h3>改判记录</h3><small>{review.overrides.length} 条，不能删除</small></header>
        {review.overrides.length ? (
          <div className="atlas-surface-body">
            <dl className="atlas-facts">
              {[...review.overrides].reverse().map((item) => (
                <Fact key={`${item.recordedAt}-${item.roleId}`} label={label(item.roleId)}>改判为{VERDICT[item.verdict].label}{item.effective ? "" : "（已失效）"}<small>{item.author}，{chinaTime(item.recordedAt)}：{item.reason}</small></Fact>
              ))}
            </dl>
          </div>
        ) : null}
      </section>
    </aside>
  );
}

function Review({ subject }: { subject: Subject }): JSX.Element {
  const roster = useApi<CouncilRoster>(["council-roster"], "/council/roster");
  const query = useApi<CouncilReview>(["council-review", subject.id], `/council/review/${subject.kind === "strategy_run" ? "run" : "fusion"}/${subject.id}`);
  const review = query.data?.data;
  const error = roster.error ?? query.error;
  if (error) return <StateView state="error" title="读不到审查结果" detail={error.message} />;
  if (!review || !roster.data) return <StateView state="loading" detail="正在审查。" />;
  const issue = contractIssue(roster.data.data, review);
  if (issue) return <StateView state="error" title="这份裁决不能使用" detail={issue} />;
  return (
    <div className="atlas-split">
      <Decision subject={subject} review={review} />
      <div className="atlas-stack">
        {PHASES.map((phase) => (
          <section className="atlas-surface" key={phase.label} aria-label={phase.label}>
            <header className="atlas-surface-header"><h3>{phase.label}</h3></header>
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
  const searches = useApi<FusionRunSummary[]>(["fusion-runs"], "/fusion/runs");
  const subjects = useMemo(() => (runs.data && searches.data ? asSubjects(runs.data.data, searches.data.data) : undefined), [runs.data, searches.data]);
  const { subject, listed, missing, select, showWithdrawn, setShowWithdrawn } = useSubject(subjects, ["run"]);
  const withdrawn = countByStanding(subjects ?? []).withdrawn;
  const error = runs.error ?? searches.error;

  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader
        eyebrow="控制"
        title="决策议事会"
        description="11 个角色各审一项。证据不足不算通过，一票否决就不能晋级。"
        actions={<WithdrawnToggle count={withdrawn} shown={showWithdrawn} onChange={setShowWithdrawn} />}
      />
      {missing ? <TruthNotice tone="warning">链接指定的运行 {missing} 不存在。{subject ? `下面是 ${subject.name}。` : ""}</TruthNotice> : null}
      {error ? <StateView state="error" title="读不到审查对象" detail={error.message} />
        : !subjects ? <StateView state="loading" detail="正在读取运行记录。" />
          : !subject ? (
            <ActionableState
              icon={Gavel}
              title={withdrawn ? "没有可以审查的结果" : "还没有可以审查的结果"}
              detail={withdrawn ? `现有 ${withdrawn} 次运行全部作废，不能晋级。` : "策略运行或因子融合搜索完成后，会出现在这里。"}
              primary={{ label: "打开策略实验室", onClick: () => navigate("/strategy") }}
            />
          ) : (
            <>
              <section className="atlas-surface" aria-label="审查对象">
                <ResultTable label="审查对象" results={listed} columns={COLUMNS} name={(item) => item.name} subjectId={subject.id} onSelect={select} />
              </section>
              <WithdrawnNotice result={subject} />
              <Review key={subject.id} subject={subject} />
            </>
          )}
    </div>
  );
}
