import { useState } from "react";
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight } from "@phosphor-icons/react";
import { Link, useSearchParams } from "react-router-dom";
import { apiDelete, apiPost } from "../../api/client";
import type { JudgedRun, StrategyDefaults, StrategyDraft, StrategyLaunchResult, StrategyManifestSummary, StrategyValidation } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { chinaTime } from "../../utils/format";
import { StandingChip } from "../research/standing";
import { TruthNotice, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { Fact } from "../workbench/parts";
import { SelectField } from "../workbench/fields";
import { DEFAULT_DRAFT, fromSaved, toRequest, withChange, type Draft } from "./draft";
import { LaunchPanel } from "./LaunchPanel";
import { StrategyForm } from "./StrategyForm";
import { t, tx } from "../../i18n";

const NEW = "";

/** Archiving keeps the record; deleting what the runs wrote is a separate, explicit choice. */
function Archive({ strategy, onArchived }: { strategy: StrategyManifestSummary; onArchived: (outcome: string) => void }): JSX.Element {
  const [step, setStep] = useState<"" | "asked" | "kept">("");
  const [outputs, setOutputs] = useState(false);
  const [error, setError] = useState("");
  const archive = async (): Promise<void> => {
    try {
      const { data } = await apiDelete<{ archivedTo: string }>(`/strategies/${strategy.id}?deleteOutputs=${outputs}`);
      onArchived(t("已归档到 {0}。", data.archivedTo));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("归档没有完成"));
    }
  };
  if (step !== "asked") return <button type="button" className="atlas-action" autoFocus={step === "kept"} onClick={() => setStep("asked")}>{t("归档")}</button>;
  return (
    <>
      <p>{tx("归档后，策略和它的运行不再出现在这里和“研究运行”。记录留在 {0}。", <code>runtime/archives/strategies</code>)}</p>
      {strategy.runCount ? <label className="atlas-check">{tx("{0}同时删除 {1} 次运行写出的文件，不能恢复", <input type="checkbox" checked={outputs} onChange={(event) => setOutputs(event.target.checked)} />, strategy.runCount)}</label> : null}
      <button type="button" className="atlas-action" data-variant="danger" onClick={archive}>{outputs ? t("归档并删除文件") : t("确认归档")}</button>
      <button type="button" className="atlas-action" autoFocus onClick={() => setStep("kept")}>{t("取消")}</button>
      {error ? <p className="job-note" role="alert">{error}</p> : null}
    </>
  );
}

function LastRun({ strategyId }: { strategyId: string }): JSX.Element {
  const runs = useApi<JudgedRun[]>(["strategy-runs"], "/strategies/runs");
  const run = runs.data?.data.find((item) => item.strategyId === strategyId);
  if (!run) return <>{runs.data ? t("还没有运行过") : t("正在读取")}</>;
  return <><StandingChip result={run} /> {run.conclusion.headline}<small>{tx("{0}　{1}", chinaTime(run.createdAt), <Link className="ops-link" to={`/runs?run=${run.runId}`}>{tx("查看运行 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link>)}</small></>;
}

function Editor({ saved, defaults, onSaved }: {
  saved: StrategyManifestSummary | undefined;
  defaults: StrategyDefaults | null | undefined;
  onSaved: (id: string) => Promise<void>;
}): JSX.Element {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState<Draft>(saved ? fromSaved(saved) : DEFAULT_DRAFT);
  const [approved, setApproved] = useState(false);
  const [busy, setBusy] = useState<"save" | "launch" | null>(null);
  const [error, setError] = useState("");
  const [done, setDone] = useState<StrategyLaunchResult["run"] | "saved" | null>(null);
  const request = toRequest(draft, defaults, false);
  const check = useQuery({
    queryKey: ["strategy-check", request],
    queryFn: ({ signal }) => apiPost<StrategyValidation>("/strategies/validate", request, signal),
    placeholderData: keepPreviousData,
  });
  const change = (part: Partial<StrategyDraft>): void => {
    setDraft((current) => withChange(current, part));
    setApproved(false);
    setDone(null);
    setError("");
  };
  const submit = async (action: "save" | "launch"): Promise<void> => {
    setBusy(action);
    setError("");
    try {
      const body = toRequest(draft, defaults, action === "launch");
      const outcome = action === "launch"
        ? (await apiPost<StrategyLaunchResult>("/strategies/launch", body)).data
        : { strategy: (await apiPost<StrategyManifestSummary>("/strategies", body)).data, run: null };
      setDone(outcome.run ?? "saved");
      setApproved(false);
      // The next save is another version of this strategy, whatever its name becomes.
      setDraft((current) => ({ ...current, id: outcome.strategy.id }));
      if (outcome.run) await Promise.all([["strategy-runs"], ["global-activity-jobs"]].map((queryKey) => queryClient.invalidateQueries({ queryKey })));
      await onSaved(outcome.strategy.id);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : t("请求没有完成"));
    } finally {
      setBusy(null);
    }
  };
  return (
    <div className="atlas-split">
      <aside className="atlas-stack">
        <LaunchPanel
          check={check} draft={draft} defaults={defaults} approved={approved} busy={busy} error={error}
          launched={done === "saved" ? null : done} saved={done === "saved"}
          onApprove={setApproved} onChange={change} onSave={() => void submit("save")} onLaunch={() => void submit("launch")}
        />
      </aside>
      <StrategyForm draft={draft} defaults={defaults} available={check.data?.data.availableHorizons.length ? check.data.data.availableHorizons : defaults?.horizons ?? []} onChange={change} />
    </div>
  );
}

export function StrategyPage(): JSX.Element {
  const [search, setSearch] = useSearchParams();
  const strategies = useApi<StrategyManifestSummary[]>(["strategies"], "/strategies");
  const defaults = useApi<StrategyDefaults | null>(["strategy-defaults"], "/strategies/defaults", undefined, { staleTime: 60_000 });
  const [archived, setArchived] = useState("");
  const requested = search.get("strategy") ?? NEW;
  // One editor per opened strategy. A first save gives the draft an id, and the URL
  // follows, but the editor that holds the draft must stay the same one.
  const [opening, setOpening] = useState(0);
  const [named, setNamed] = useState<{ id: string; editor: string } | null>(null);
  const editor = named?.id === requested ? named.editor : `${opening}:${requested}`;
  const all = strategies.data?.data ?? [];
  const opened = all.find((strategy) => strategy.id === requested);
  const open = (id: string): void => {
    setArchived("");
    setNamed(null);
    setOpening((count) => count + 1);
    setSearch(id ? { strategy: id } : {}, { replace: true });
  };
  const ready = !defaults.isPending && (!requested || !strategies.isPending);
  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader eyebrow={t("研究")} title={t("策略实验室")} description={t("写清要验证什么。通过检查后，在真实数据上跑一次完整的训练和回测。")} />
      {archived ? <TruthNotice>{archived}</TruthNotice> : null}
      {strategies.data && requested && !opened ? <TruthNotice tone="warning">{t("没有找到策略 {0}，它可能已经归档。", requested)}</TruthNotice> : null}
      {defaults.data && !defaults.data.data ? <TruthNotice tone="warning">{t("这台机器上没有认证数据 runtime/data/gold/full_universe_r29，需要先构建。")}</TruthNotice> : null}
      {all.length ? (
        <section className="atlas-surface" aria-label={t("已保存的策略")}>
          <div className="atlas-surface-body atlas-form">
            <SelectField label={t("策略")} value={opened?.id ?? NEW} options={[[NEW, t("新策略")], ...all.map((strategy) => [strategy.id, strategy.name] as const)]} onChange={open} />
            {opened ? (
              <dl className="atlas-facts" data-columns="2" data-wide="true">
                <Fact label={t("版本")}>{tx("{0} 个{1}", opened.versionCount, <small>{t("最近一版 {0}", chinaTime(opened.updatedAt ?? opened.createdAt))}</small>)}</Fact>
                <Fact label={t("最近一次运行")}><LastRun strategyId={opened.id} /></Fact>
              </dl>
            ) : null}
            {opened ? <div className="atlas-row" data-wide="true"><Archive key={opened.id} strategy={opened} onArchived={async (outcome) => { await strategies.refetch(); open(NEW); setArchived(outcome); }} /></div> : null}
          </div>
        </section>
      ) : null}
      {strategies.error ? <StateView state="error" title={t("读不出已保存的策略")} detail={strategies.error.message} /> : null}
      {ready ? (
        <Editor
          key={editor} saved={opened} defaults={defaults.data?.data}
          onSaved={async (id) => {
            await strategies.refetch();
            setNamed({ id, editor });
            setSearch({ strategy: id }, { replace: true });
          }}
        />
      ) : <StateView state="loading" />}
    </div>
  );
}
