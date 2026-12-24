import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiPost } from "../../api/client";
import type { FusionOptions, JobSummary } from "../../api/types";
import { formatNumber } from "../../utils/format";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { NumberField, SelectField } from "../workbench/fields";
import { Fact } from "../workbench/parts";
import { MIN_FACTORS, defaultDraft, searchRequest, trialPlan, type SearchDraft } from "./search";

const count = (value: number | null): string => (value === null ? "未知" : formatNumber(value, 0));

/** Choose factors, see what it costs, launch. Inputs are fixed to the certified panel. */
export function SearchLauncher({ options, running }: { options: FusionOptions; running: boolean }): JSX.Element {
  const queryClient = useQueryClient();
  const [changes, setChanges] = useState<Partial<SearchDraft>>({});
  const draft: SearchDraft = { ...defaultDraft(options), ...changes };
  const change = (next: Partial<SearchDraft>): void => setChanges({ ...changes, ...next });
  const launch = useMutation({
    mutationFn: () => apiPost<JobSummary>("/jobs/fusion-search", searchRequest(draft, options)),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["global-activity-jobs"] }),
  });
  const plan = trialPlan(draft);
  const { priorTrials } = options;
  const every = draft.factors.length === options.factors.length;
  const obstacle = running ? "已有一个搜索在运行。"
    : priorTrials === null ? "试验台账校验不过，命令会拒绝启动。请先修复 runtime/state/trial_ledger.jsonl。"
      : draft.factors.length < MIN_FACTORS ? `至少选 ${MIN_FACTORS} 个因子。`
        : null;

  return (
    <div className="atlas-split">
      <section className="atlas-surface" aria-label="搜索设置">
        <header className="atlas-surface-header">
          <h2>参与融合的因子</h2>
          <button type="button" className="atlas-action" onClick={() => change({ factors: every ? [] : options.factors.map(({ name }) => name) })}>{every ? "全部取消" : "全部选中"}</button>
        </header>
        <div className="atlas-surface-body">
          <fieldset className="atlas-field">
            <legend className="sr-only">参与融合的因子</legend>
            <div className="atlas-form">
              {options.factors.map(({ name, label }) => (
                <label key={name} className="atlas-check" title={name}>
                  <input
                    type="checkbox"
                    checked={draft.factors.includes(name)}
                    onChange={(event) => change({ factors: options.factors.map((factor) => factor.name).filter((item) => (item === name ? event.target.checked : draft.factors.includes(item))) })}
                  />
                  {label}
                </label>
              ))}
            </div>
          </fieldset>
          <div className="atlas-form">
            <SelectField label="持有周期" value={String(draft.horizon)} options={options.horizons.map((days) => [String(days), `${days} 个交易日`] as const)} onChange={(days) => change({ horizon: Number(days) })} />
            <NumberField label="持仓数" value={draft.topK} min={10} max={500} onCommit={(topK) => change({ topK })} />
            <NumberField label="滚动验证折数" value={draft.folds} min={3} max={12} onCommit={(folds) => change({ folds })} />
            <NumberField label="每次换仓的成本（bps）" value={draft.costBps} min={1} max={500} hint={`一买一卖合计。按标准费率，2023-08-28 之前约 ${options.roundTripCostBps}，之后约 ${options.roundTripCostBpsNow}`} onCommit={(costBps) => change({ costBps })} />
          </div>
          <label className="atlas-check">
            <input type="checkbox" checked={draft.genetic} onChange={(event) => change({ genetic: event.target.checked })} />
            加上遗传算法。只在训练段拟合，耗时大约翻倍
          </label>
        </div>
      </section>
      <aside className="atlas-stack">
        <section className="atlas-surface" aria-label="启动">
          <header className="atlas-surface-header"><h2>启动</h2></header>
          <div className="atlas-surface-body">
            <dl className="atlas-facts">
              <Fact label="方案">{plan.total} 个<small>{plan.parts}</small></Fact>
              <Fact label="累计试验">{priorTrials === null ? "读不到" : `${priorTrials} 次，加上这次 ${priorTrials + plan.total} 次`}<small>次数越多，DSR 越难通过。启动后就计入，停止也不退回。</small></Fact>
              <Fact label="数据">{options.start} 至 {options.quarantinedFrom} 之前<small>{count(options.symbols)} 只股票。{options.quarantinedFrom} 起是隔离窗，搜索会自动剔除。</small></Fact>
              <Fact label="能证明什么">只能用来探索<small>六项研究检查里有四项测不了：没有指数收益，SPA 检验也就做不了；面板没有可见时间；没有封存的留出段。</small></Fact>
            </dl>
            <div className="atlas-row"><button type="button" className="atlas-action" data-variant="primary" disabled={Boolean(obstacle) || launch.isPending} onClick={() => launch.mutate()}>{launch.isPending ? "正在启动" : "启动搜索"}</button></div>
            {obstacle ? <p className="job-note">{obstacle}</p> : <p className="atlas-note">要读取 {count(options.rows)} 行，可能要半小时以上。</p>}
            {launch.error ? <TruthNotice tone="warning">{launch.error.message}</TruthNotice> : null}
          </div>
        </section>
      </aside>
    </div>
  );
}
