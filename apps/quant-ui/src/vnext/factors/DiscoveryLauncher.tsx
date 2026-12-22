import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiPost } from "../../api/client";
import type { DiscoveryInputs, JobSummary } from "../../api/types";
import { formatNumber } from "../../utils/format";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { SelectField } from "../workbench/fields";
import { Fact } from "../workbench/parts";
import { candidateLimit, defaultDiscovery, discoveryRequest } from "./discovery";

/** Start one search for new formulas. Inputs are fixed to the certified panel. */
export function DiscoveryLauncher({ inputs, running }: { inputs: DiscoveryInputs; running: boolean }): JSX.Element {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState(() => defaultDiscovery(inputs));
  const launch = useMutation({
    mutationFn: () => apiPost<JobSummary>("/jobs/factor-discovery", discoveryRequest(draft, inputs)),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["global-activity-jobs"] }),
  });
  const { priorTrials } = inputs;
  const limit = candidateLimit(draft);
  const upTo = draft.languageModel ? "最多 " : "";
  const obstacle = running ? "已有一次因子发现在运行。"
    : priorTrials === null ? "试验台账校验不过，命令会拒绝启动。请先修复 runtime/state/trial_ledger.jsonl。"
      : draft.languageModel && !draft.network ? "语言模型要联网。请单独勾选允许联网，或取消语言模型。"
        : null;

  return (
    <div className="atlas-split">
      <section className="atlas-surface" aria-label="因子发现设置">
        <header className="atlas-surface-header"><h3>设置</h3></header>
        <div className="atlas-surface-body">
          <div className="atlas-form">
            <SelectField label="预测周期" value={String(draft.horizon)} options={inputs.horizons.map((days) => [String(days), `${days} 个交易日`] as const)} onChange={(days) => setDraft({ ...draft, horizon: Number(days) })} />
          </div>
          <label className="atlas-check">
            <input type="checkbox" checked={draft.languageModel} onChange={(event) => setDraft({ ...draft, languageModel: event.target.checked, network: false })} />
            让语言模型提出新公式
          </label>
          {draft.languageModel ? (
            <label className="atlas-check">
              <input type="checkbox" checked={draft.network} onChange={(event) => setDraft({ ...draft, network: event.target.checked })} />
              允许联网。会把研究假设、试过的公式和它们的得分发给模型服务商，不发行情
            </label>
          ) : null}
        </div>
      </section>
      <aside className="atlas-surface" aria-label="启动因子发现">
        <header className="atlas-surface-header"><h3>启动</h3></header>
        <div className="atlas-surface-body">
          <dl className="atlas-facts">
            <Fact label="候选">{upTo}{limit} 个<small>{draft.languageModel ? "第一轮是固定模板，之后由语言模型提出。没配好时退回模板，结果里会写明。" : "都是固定模板。数据没变时，再跑一次结果一样，只会增加试验次数。"}</small></Fact>
            <Fact label="累计试验">{priorTrials === null ? "读不到" : `${priorTrials} 次，加上这次${upTo ? "最多" : ""} ${priorTrials + limit} 次`}</Fact>
            <Fact label="数据">{inputs.start} 至 {inputs.quarantinedFrom} 之前<small>{inputs.symbols === null ? "股票数未知" : `${formatNumber(inputs.symbols, 0)} 只股票`}。买不进的日子不在面板里，带回看窗口的公式会跳过它们。</small></Fact>
            <Fact label="入选说明什么">只能当候选<small>只过了一段验证数据的显著性门。没有独立确认之前，不能进训练。</small></Fact>
          </dl>
          <div className="atlas-row"><button type="button" className="atlas-action" data-variant="primary" disabled={Boolean(obstacle) || launch.isPending} onClick={() => launch.mutate()}>{launch.isPending ? "正在启动" : "启动因子发现"}</button></div>
          {obstacle ? <p className="job-note">{obstacle}</p> : <p className="atlas-note">约占 7 GB 内存。不用语言模型时，通常不到一分钟。</p>}
          {launch.error ? <TruthNotice tone="warning">{launch.error.message}</TruthNotice> : null}
        </div>
      </aside>
    </div>
  );
}
