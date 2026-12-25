import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiPost } from "../../api/client";
import type { DiscoveryInputs, JobSummary } from "../../api/types";
import { refreshJobs } from "../../domain/jobs";
import { formatNumber } from "../../utils/format";
import { PastDuration } from "../operations/PastDuration";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { SelectField } from "../workbench/fields";
import { Fact } from "../workbench/parts";
import { candidateLimit, defaultDiscovery, discoveryRequest } from "./discovery";
import { t, tx } from "../../i18n";

/** Start one search for new formulas. Inputs are fixed to the certified panel. */
export function DiscoveryLauncher({ inputs, running }: { inputs: DiscoveryInputs; running: boolean }): JSX.Element {
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState(() => defaultDiscovery(inputs));
  const launch = useMutation({
    mutationFn: () => apiPost<JobSummary>("/jobs/factor-discovery", discoveryRequest(draft, inputs)),
    onSuccess: () => refreshJobs(queryClient),
  });
  const { priorTrials } = inputs;
  const limit = candidateLimit(draft);
  const upTo = draft.languageModel ? t("最多 ") : "";
  const obstacle = running ? t("已有一次因子发现在运行。")
    : priorTrials === null ? t("试验台账校验不过，命令会拒绝启动。请先修复 runtime/state/trial_ledger.jsonl。")
      : draft.languageModel && !draft.network ? t("语言模型要联网。请单独勾选允许联网，或取消语言模型。")
        : null;

  return (
    <div className="atlas-split">
      <section className="atlas-surface" aria-label={t("因子发现设置")}>
        <header className="atlas-surface-header"><h2>{t("设置")}</h2></header>
        <div className="atlas-surface-body">
          <div className="atlas-form">
            <SelectField label={t("预测周期")} value={String(draft.horizon)} options={inputs.horizons.map((days) => [String(days), t("{0} 个交易日", days)] as const)} onChange={(days) => setDraft({ ...draft, horizon: Number(days) })} />
          </div>
          <label className="atlas-check">
            {tx("{0}让语言模型提出新公式", <input type="checkbox" checked={draft.languageModel} onChange={(event) => setDraft({ ...draft, languageModel: event.target.checked, network: false })} />)}</label>
          {draft.languageModel ? (
            <label className="atlas-check">
              {tx("{0}允许联网。会把研究假设、试过的公式和它们的得分发给模型服务商，不发行情", <input type="checkbox" checked={draft.network} onChange={(event) => setDraft({ ...draft, network: event.target.checked })} />)}</label>
          ) : null}
        </div>
      </section>
      <aside className="atlas-surface" aria-label={t("启动因子发现")}>
        <header className="atlas-surface-header"><h2>{t("启动")}</h2></header>
        <div className="atlas-surface-body">
          <dl className="atlas-facts">
            <Fact label={t("候选")}>{tx("{0}{1} 个{2}", upTo, limit, <small>{draft.languageModel ? t("第一轮是固定模板，之后由语言模型提出。没配好时退回模板，结果里会写明。") : t("都是固定模板。数据没变时，再跑一次结果一样，只会增加试验次数。")}</small>)}</Fact>
            <Fact label={t("同类累计试验")}>{priorTrials === null ? t("读不到") : t("{0} 次，加上这次{1} {2} 次", priorTrials, upTo ? t("最多") : "", priorTrials + limit)}</Fact>
            <Fact label={t("数据")}>{tx("{0} 至 {1} 之前{2}", inputs.start, inputs.quarantinedFrom, <small>{t("{0}。买不进的日子不在面板里，带回看窗口的公式会跳过它们。", inputs.symbols === null ? t("股票数未知") : t("{0} 只股票", formatNumber(inputs.symbols, 0)))}</small>)}</Fact>
            <PastDuration command="synthesize-factors-v7" />
            <Fact label={t("入选说明什么")}>{tx("只能当候选{0}", <small>{t("只说明在一段验证数据上显著。没有独立确认之前，不能进训练。")}</small>)}</Fact>
          </dl>
          <div className="atlas-row"><button type="button" className="atlas-action" data-variant="primary" disabled={Boolean(obstacle) || launch.isPending} onClick={() => launch.mutate()}>{launch.isPending ? t("正在启动") : t("启动因子发现")}</button></div>
          {obstacle ? <p className="job-note">{obstacle}</p> : <p className="atlas-note">{t("约占 7 GB 内存。")}</p>}
          {launch.error ? <TruthNotice tone="warning">{launch.error.message}</TruthNotice> : null}
        </div>
      </aside>
    </div>
  );
}
