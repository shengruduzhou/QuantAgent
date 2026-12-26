import { useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { apiPost } from "../../api/client";
import type { Factor, FactorEvaluation, FactorReview } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { beijingTime, formatNumber } from "../../utils/format";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Field, SelectField } from "../workbench/fields";
import { Fact, Path } from "../workbench/parts";
import { Term } from "../workbench/Term";
import { gap, t, tx } from "../../i18n";

const ACTION: Record<FactorReview["action"], string> = { approve: t("赞成使用"), revise: t("要修改"), reject: t("反对使用"), deprecate: t("建议停用") };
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
  // Approving needs evidence; the server refuses it without a valid reading too.
  const noGround = factor.state !== "measured" ? t("现在不能选“赞成使用”：这个因子没有读数。") : factor.fault === "average_price" ? t("现在不能选“赞成使用”：这个因子的读数作废，不能引用。")
    : factor.fault ? t("现在不能选“赞成使用”：这个因子的读数存疑，不能引用。") : "";
  const offered = (Object.entries(ACTION) as [FactorReview["action"], string][]).filter(([id]) => id !== "approve" || !noGround);
  const submit = (event: FormEvent): void => {
    event.preventDefault();
    save.mutate();
  };
  return (
    <>
    <p>{[noGround, t("意见只存档，本身不改变因子的使用。因子要用于选股，须先通过登记过的收益检验：只用当时已知的数据选因子，扣除成本后比等权组合多赚出登记的幅度。")].filter(Boolean).join(gap)}{gap}
      <Link className="ops-link" to="/runs#questions">{t("看登记过的检验")}</Link></p>
    <details>
      <summary>{t("人工意见 {0}", reviews.data?.data.length ?? "")}</summary>
      <div className="atlas-stack">
        {reviews.error ? <TruthNotice tone="warning">{t("读不到意见：{0}", reviews.error.message)}</TruthNotice> : null}
        {reviews.data?.data.length ? (
          <ul className="issue-list">{reviews.data.data.map((review) => <li key={review.id}><strong>{ACTION[review.action]}</strong><p>{review.note}</p><p>{beijingTime(review.createdAt)}</p>{review.action === "approve" && noGround ? <p>{t("这个因子现在没有可以引用的读数，这条赞成没有依据。")}</p> : null}</li>)}</ul>
        ) : null}
        <form className="atlas-stack" onSubmit={submit}>
          <SelectField label={t("意见")} value={action} options={offered} onChange={setAction} />
          <Field label={t("理由")} hint={t("提交后不能删除。")}>
            {(control) => <textarea {...control} rows={3} maxLength={2_000} value={note} onChange={(event) => setNote(event.target.value)} />}
          </Field>
          <div className="atlas-row"><button type="submit" className="atlas-action" disabled={note.trim().length < SHORTEST_NOTE || save.isPending}>{t("记录意见")}</button></div>
          {save.error ? <TruthNotice tone="warning">{save.error.message}</TruthNotice> : null}
        </form>
      </div>
    </details>
    </>
  );
}

/** "…的 10 日相关越低（波动越大，影响越大）": the direction belongs to the quantity, so what qualifies it comes last. */
function direction(quantity: string, say: (what: string, qualified: string) => string): string {
  const [, what = quantity, qualified = ""] = /^(.+?)(（[^（）]*）|\s\([^()]*\))?$/.exec(quantity) ?? [];
  return say(what, qualified);
}

/** One factor: what it is, what was measured, where that came from. */
export function FactorDetail({ factor, evaluation }: { factor: Factor; evaluation: FactorEvaluation | undefined }): JSX.Element {
  const days = evaluation?.horizonDays;
  const after = days ? t("之后 {0} 日", days) : t("之后");
  const invalid = factor.fault === "average_price";
  // Made with a wrong input: neither the size of the number nor its sign is explained.
  const wrong = factor.fault && (invalid ? t("作废，等重新评估") : t("存疑，等重新评估"));
  const meaning = [...factor.falls.map((quantity) => direction(quantity, (what, qualified) => t("{0}越低{1}", what, qualified))),
    ...factor.rises.map((quantity) => direction(quantity, (what, qualified) => t("{0}越高{1}", what, qualified)))];
  return (
    <aside id="factor" className="atlas-surface" aria-label={t("选中的因子")}>
      <header className="atlas-surface-header"><h2>{factor.name}</h2><small>{factor.family}</small></header>
      <div className="atlas-surface-body">
        <dl className="atlas-facts" data-withdrawn={invalid}>
          <Fact label={t("定义")}>{factor.description ?? t("没有文字说明，看代码")}</Fact>
          {meaning.length ? (
            <Fact label={t("因子值越高，表示")}>
              <ul className="reason-list">{meaning.map((line) => <li key={line}>{line}</li>)}</ul>
              <small>{t("“排名”和当天全部股票比，“位置”和自己最近几日比；加权时越近的日子权重越大。")}</small>
            </Fact>
          ) : null}
          {factor.formula ? <Fact label={t("公式")}><code>{factor.formula}</code></Fact> : null}
          {factor.state === "measured" ? (
            <>
              {wrong ? <Fact label={invalid ? t("读数作废") : t("读数存疑")}>{factor.note}</Fact> : null}
              <Fact label={<Term id="rank-ic">rank IC</Term>}>
                <span className={wrong ? "atlas-figure small" : "atlas-figure"}>{formatNumber(factor.rankIc, 4)}</span>
                <small>{wrong ?? ((factor.rankIc ?? 0) >= 0 ? t("因子值越高，{0}的收益名次平均越靠前。只说明排序，相关很弱，也没有扣成本。", after)
                  : t("因子值越高，{0}的收益名次平均越靠后，要反着用。只说明排序，相关很弱，也没有扣成本。", after))}</small>
              </Fact>
              <Fact label={<Term id="icir">ICIR</Term>}>
                <span data-figure="true">{formatNumber(factor.icir)}</span>
                <small>{wrong ?? t("每日 rank IC 的平均值除以它的波动，离 0 越远越稳定。")}</small>
              </Fact>
              <Fact label={t("交易日")}>{t("{0} 天", formatNumber(factor.dates, 0))}</Fact>
            </>
          ) : <Fact label={t("读数")}>{factor.state === "not_computable" ? t("无法计算") : t("没有评估过")}<small>{factor.note ?? t("不能判断它有没有用。要先由研究部门在认证面板上评估。")}</small></Fact>}
          {evaluation ? <Fact label={t("评估于")}>{beijingTime(evaluation.evaluatedAt)}<small><Path>{evaluation.sourcePath}</Path></small></Fact> : null}
          {factor.codeLocation ? <Fact label={t("代码")}><Path>{factor.codeLocation}</Path></Fact> : null}
          {factor.alias ? <Fact label={t("别名")}>{factor.alias}<small>{t("训练流程用这个名字，公式相同。")}</small></Fact> : null}
        </dl>
        {evaluation ? <Link className="ops-link" to={`/runtime?query=${encodeURIComponent(evaluation.id)}`}>{tx("打开评估目录 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link> : null}
        <Reviews key={factor.name} factor={factor} />
      </div>
    </aside>
  );
}
