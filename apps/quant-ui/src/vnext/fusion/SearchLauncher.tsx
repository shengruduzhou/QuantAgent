import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiPost } from "../../api/client";
import type { FusionOptions, JobSummary } from "../../api/types";
import { refreshJobs } from "../../domain/jobs";
import { formatNumber } from "../../utils/format";
import { PastDuration } from "../operations/PastDuration";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { NumberField, SelectField, allRight } from "../workbench/fields";
import { Fact } from "../workbench/parts";
import { MIN_FACTORS, defaultDraft, searchRequest, trialPlan, type SearchDraft } from "./search";
import { t, tx } from "../../i18n";

const count = (value: number | null): string => (value === null ? t("未知") : formatNumber(value, 0));

/** Choose factors, see what it costs, launch. Inputs are fixed to the certified panel. */
export function SearchLauncher({ options, running }: { options: FusionOptions; running: boolean }): JSX.Element {
  const queryClient = useQueryClient();
  const [changes, setChanges] = useState<Partial<SearchDraft>>({});
  const draft: SearchDraft = { ...defaultDraft(options), ...changes };
  const change = (next: Partial<SearchDraft>): void => setChanges({ ...changes, ...next });
  const launch = useMutation({
    mutationFn: () => apiPost<JobSummary>("/jobs/fusion-search", searchRequest(draft, options)),
    onSuccess: () => refreshJobs(queryClient),
  });
  const plan = trialPlan(draft);
  const { priorTrials } = options;
  const every = draft.factors.length === options.factors.length;
  const obstacle = running ? t("已有一个搜索在运行。")
    : priorTrials === null ? t("试验台账校验不过，命令会拒绝启动。请先修复 runtime/state/trial_ledger.jsonl。")
      : draft.factors.length < MIN_FACTORS ? t("至少选 {0} 个因子。", MIN_FACTORS)
        : null;

  return (
    <div className="atlas-split">
      <section className="atlas-surface" aria-label={t("搜索设置")}>
        <header className="atlas-surface-header">
          <h2>{t("参与融合的因子")}</h2>
          <button type="button" className="atlas-action" onClick={() => change({ factors: every ? [] : options.factors.map(({ name }) => name) })}>{every ? t("全部取消") : t("全部选中")}</button>
        </header>
        <div className="atlas-surface-body">
          <fieldset className="atlas-field">
            <legend className="sr-only">{t("参与融合的因子")}</legend>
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
            <SelectField label={t("持有周期")} value={String(draft.horizon)} options={options.horizons.map((days) => [String(days), t("{0} 个交易日", days)] as const)} onChange={(days) => change({ horizon: Number(days) })} />
            <NumberField label={t("持仓数")} value={draft.topK} whole min={10} max={500} onCommit={(topK) => change({ topK })} />
            <NumberField label={t("滚动验证折数")} value={draft.folds} whole min={3} max={12} onCommit={(folds) => change({ folds })} />
            <NumberField label={t("每次换仓的成本（基点，1 基点 = 0.01%）")} value={draft.costBps} min={1} max={500} hint={t("一买一卖合计。按标准费率和滑点，2023-08-28 之前约 {0}，之后约 {1}", options.roundTripCostBps, options.roundTripCostBpsNow)} onCommit={(costBps) => change({ costBps })} />
          </div>
          <label className="atlas-check">
            {tx("{0}加上遗传算法。只在训练段拟合，会更慢，慢多少没有测过", <input type="checkbox" checked={draft.genetic} onChange={(event) => change({ genetic: event.target.checked })} />)}</label>
        </div>
      </section>
      <aside className="atlas-stack">
        <section className="atlas-surface" aria-label={t("启动")}>
          <header className="atlas-surface-header"><h2>{t("启动")}</h2></header>
          <div className="atlas-surface-body">
            <dl className="atlas-facts">
              <Fact label={t("方案")}>{tx("{0} 个{1}", plan.total, <small>{plan.parts}</small>)}</Fact>
              <Fact label={t("同类累计试验")}>{priorTrials === null ? t("读不到") : t("{0} 次，加上这次 {1} 次", priorTrials, priorTrials + plan.total)}<small>{t("次数越多，扣除试验次数后的 Sharpe 概率（DSR）越难达标。启动后就计入，停止也不退回。")}</small></Fact>
              <Fact label={t("数据")}>{tx("{0} 至 {1} 之前{2}", options.start, options.quarantinedFrom, <small>{t("{0} 只股票。{1} 起是隔离期（这段数据不许用来研究），搜索会自动剔除。", count(options.symbols), options.quarantinedFrom)}</small>)}</Fact>
              <PastDuration command="search-factor-fusion" />
              <Fact label={t("能证明什么")}>{tx("只能用来探索{0}", <small>{t("六项研究检查里有四项测不了：没有指数收益，“挑最好的方案是否只是运气”检验（SPA）也做不了；数据没有记录每个值何时可知；没有封存的留出段。")}</small>)}</Fact>
            </dl>
            <div className="atlas-row"><button type="button" className="atlas-action" data-variant="primary" disabled={Boolean(obstacle) || launch.isPending} onClick={(event) => { if (allRight(event.currentTarget)) launch.mutate(); }}>{launch.isPending ? t("正在启动") : t("启动搜索")}</button></div>
            {obstacle ? <p className="job-note">{obstacle}</p> : <p className="atlas-note">{t("要读取 {0} 行。", count(options.rows))}</p>}
            {launch.error ? <TruthNotice tone="warning">{launch.error.message}</TruthNotice> : null}
          </div>
        </section>
      </aside>
    </div>
  );
}
