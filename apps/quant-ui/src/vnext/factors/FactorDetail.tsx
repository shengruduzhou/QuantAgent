import { useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { apiPost } from "../../api/client";
import type { Factor, FactorEvaluation, FactorReview } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { chinaTime, formatNumber } from "../../utils/format";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Field, SelectField } from "../workbench/fields";
import { Fact } from "../workbench/parts";

const ACTION: Record<FactorReview["action"], string> = { approve: "赞成使用", revise: "要修改", reject: "反对使用", deprecate: "建议停用" };
const SHORTEST_NOTE = 3;

function Reviews({ factor }: { factor: Factor }): JSX.Element {
  const queryClient = useQueryClient();
  const path = `/factors/${encodeURIComponent(factor.name)}/reviews`;
  const reviews = useApi<FactorReview[]>(["factor-reviews", factor.name], path);
  const [action, setAction] = useState<FactorReview["action"]>("revise");
  const [note, setNote] = useState("");
  const save = useMutation({
    mutationFn: () => apiPost<FactorReview>(path, { action, note: note.trim() }),
    onSuccess: () => {
      setNote("");
      return queryClient.invalidateQueries({ queryKey: ["factor-reviews", factor.name] });
    },
  });
  // Approving needs evidence; the server refuses it without a reading too.
  const offered = (Object.entries(ACTION) as [FactorReview["action"], string][]).filter(([id]) => id !== "approve" || factor.state === "measured");
  const submit = (event: FormEvent): void => {
    event.preventDefault();
    save.mutate();
  };
  return (
    <details>
      <summary>人工意见 {reviews.data?.data.length ?? ""}</summary>
      <div className="atlas-stack">
        {reviews.error ? <TruthNotice tone="warning">读不到意见：{reviews.error.message}</TruthNotice> : null}
        {reviews.data?.data.length ? (
          <ul className="issue-list">{reviews.data.data.map((review) => <li key={review.id}><strong>{ACTION[review.action]}</strong><p>{review.note}</p><p>{chinaTime(review.createdAt)}</p></li>)}</ul>
        ) : null}
        <form className="atlas-stack" onSubmit={submit}>
          <SelectField label="意见" value={action} options={offered} onChange={setAction} />
          <Field label="理由" hint="只留痕，不能删除，也不改变因子的使用。">
            {(control) => <textarea {...control} rows={3} maxLength={2_000} value={note} onChange={(event) => setNote(event.target.value)} />}
          </Field>
          <div className="atlas-row"><button type="submit" className="atlas-action" disabled={note.trim().length < SHORTEST_NOTE || save.isPending}>记录意见</button></div>
          {save.error ? <TruthNotice tone="warning">{save.error.message}</TruthNotice> : null}
        </form>
      </div>
    </details>
  );
}

/** One factor: what it is, what was measured, where that came from. */
export function FactorDetail({ factor, evaluation }: { factor: Factor; evaluation: FactorEvaluation | undefined }): JSX.Element {
  const days = evaluation?.horizonDays;
  const after = days ? `之后 ${days} 日` : "之后";
  return (
    <aside className="atlas-surface" aria-label="选中的因子">
      <header className="atlas-surface-header"><h3>{factor.name}</h3><small>{factor.family}</small></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts">
          <Fact label="定义">{factor.description ?? "没有文字说明，看代码"}</Fact>
          {factor.state === "measured" ? (
            <>
              <Fact label="rank IC"><span className="atlas-figure">{formatNumber(factor.rankIc, 4)}</span><small>{(factor.rankIc ?? 0) >= 0 ? `因子值高的股票，${after}平均涨得多。` : `因子值高的股票，${after}平均涨得少，要反着用。`}</small></Fact>
              <Fact label="ICIR">{formatNumber(factor.icir)}<small>每日 rank IC 的平均值除以它的波动，离 0 越远越稳定。</small></Fact>
              <Fact label="交易日">{formatNumber(factor.dates, 0)} 天</Fact>
            </>
          ) : <Fact label="读数">{factor.state === "not_computable" ? "算不出" : "没有评估过"}<small>{factor.note ?? "不能判断它有没有用。要先由研究部门在认证面板上评估。"}</small></Fact>}
          {evaluation ? <Fact label="评估于">{chinaTime(evaluation.evaluatedAt)}<small><code>{evaluation.sourcePath}</code></small></Fact> : null}
          {factor.codeLocation ? <Fact label="代码"><code>{factor.codeLocation}</code></Fact> : null}
          {factor.alias ? <Fact label="别名">{factor.alias}<small>训练流程用这个名字，公式相同。</small></Fact> : null}
        </dl>
        {evaluation ? <Link className="ops-link" to={`/runtime?query=${encodeURIComponent(evaluation.id)}`}>打开评估目录 <ArrowRight size={12} aria-hidden="true" /></Link> : null}
        <Reviews key={factor.name} factor={factor} />
      </div>
    </aside>
  );
}
