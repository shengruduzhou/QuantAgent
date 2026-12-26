import { useCallback } from "react";
import { useQueries, type UseQueryResult } from "@tanstack/react-query";
import { apiGet } from "../../api/client";
import type { ApiResponse } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { formatNumber } from "../../utils/format";
import { buttonName, glossed, useFormulaChoice, type FormulaInfo, type FormulaResult } from "./formulas";
import { t } from "../../i18n";

interface Computed { results: FormulaResult[]; waiting: number; failed: number }

/** The owner's formulas: which there are, which are on, and what they say of this stock. `held`: its history is on this machine. */
export function useFormulas(symbol: string, held: boolean): Computed & { files: FormulaInfo[]; chosen: string[]; toggle: (name: string) => void } {
  const files = useApi<FormulaInfo[]>(["market-formulas"], "/market/formulas", undefined, { staleTime: 60_000 }).data?.data ?? [];
  const [chosen, toggle] = useFormulaChoice();
  // in the order they were switched on: the panes hold the newest ones
  const on = held ? chosen.flatMap((name) => files.filter((file) => file.name === name && file.computable)) : [];
  // Combined by the query library, so that the chart is not rebuilt by a page that drew itself again.
  const combine = useCallback((answers: Array<UseQueryResult<ApiResponse<FormulaResult | null>>>): Computed => ({
    results: answers.flatMap((answer) => (answer.data?.data?.computable ? [answer.data.data] : [])),
    waiting: answers.filter((answer) => answer.isPending).length,
    failed: answers.filter((answer) => answer.isError || (answer.data && !answer.data.data?.computable)).length,
  }), []);
  const computed = useQueries({
    queries: on.map(({ name }) => ({
      queryKey: ["market-formula", symbol, name],
      queryFn: ({ signal }: { signal: AbortSignal }) => apiGet<FormulaResult | null>(`/market/stocks/${encodeURIComponent(symbol)}/formula`, { name }, signal),
      staleTime: 120_000,
    })),
    combine,
  });
  return { ...computed, files, chosen, toggle };
}

export function FormulaPicker({ files, chosen, toggle, held, waiting, failed }: ReturnType<typeof useFormulas> & { held: boolean }): JSX.Element | null {
  if (!files.length) return null;
  return (
    <div className="formula-picker" role="group" aria-label={t("我的指标")}>
      <b>{t("我的指标")}</b>
      {files.filter(({ computable }) => computable).map(({ name, ownerTitle }) => (
        <button key={name} type="button" className="atlas-action" aria-pressed={chosen.includes(name)} disabled={!held} title={ownerTitle ?? undefined} onClick={() => toggle(name)}>{name}{buttonName(name) === name ? null : <small className="formula-gloss"> {buttonName(name)}</small>}</button>
      ))}
      <span aria-live="polite">{waiting ? t("正在计算 {0} 个指标", waiting) : failed ? t("{0} 个指标没有算出来", failed) : null}</span>
      {held ? null : <p>{t("本机没有这只股票的历史日线，指标算不了。")}</p>}
    </div>
  );
}

/** What has to be known before the marks are read, and which files are not computed. */
export function FormulaCautions({ files }: { files: FormulaInfo[] }): JSX.Element | null {
  if (!files.length) return null;
  const refused = new Map<string, string[]>();
  for (const { name, computable, reason } of files) if (!computable) refused.set(reason ?? "", [...(refused.get(reason ?? "") ?? []), name]);
  return (
    <div className="formula-cautions">
      <p>{t("信号要到当天收盘后才知道。这些信号能不能赚钱，还没有人检验过。")}</p>
      <p>{t("2026-05-19 以后的标记落在盲测期内：在这里看过，以后检验这些信号时这段日子就不能当作没看过的数据。")}</p>
      {[...refused].map(([reason, names]) => <p key={reason}>{t("{0}：{1}", names.map(glossed).join(t("、")), reason)}</p>)}
    </div>
  );
}

/** What each formula that is on gives for the last day, in the owner's words and ours, and what it cannot say. */
export function FormulaResults({ results }: { results: FormulaResult[] }): JSX.Element | null {
  if (!results.length) return null;
  // A sentence that two formulas share is said once.
  const all = results.flatMap(({ notes }) => notes);
  const shared = [...new Set(all.filter((note, index) => all.indexOf(note) !== index))];
  return (
    <>
      {results.map((result) => (
        <section key={result.name} className="atlas-surface formula-card" aria-label={result.name}>
          <header className="atlas-surface-header"><h2>{glossed(result.name)}</h2><small>{t("{0} 的数值", result.lastDay)}</small></header>
          <div className="atlas-surface-body">
            <dl className="formula-outputs">{result.outputs.map(({ name, value }) => <div key={name}><dt>{glossed(name)}</dt><dd>{value === null ? "—" : formatNumber(value)}</dd></div>)}</dl>
            <div className="formula-notes">
              {result.ownerComments?.map((comment) => <p key={comment} className="formula-hint formula-owner">{comment}</p>)}
              {result.about?.map((sentence) => <p key={sentence} className="formula-about">{sentence}</p>)}
              {result.notes.filter((note) => !shared.includes(note)).map((note) => <p key={note} className="formula-hint">{note}</p>)}
              <p className="formula-hint">{t("颜色按公式注释的写法读作 RRGGBB（通达信本身按相反的次序读），再换成当前主题里同一色调的颜色。")}</p>
            </div>
            {result.unknown.length ? (
              <details className="formula-gaps">
                <summary>{t("历史上有 {0} 段算不出来", result.unknown.length)}</summary>
                <ul className="formula-said">
                  {result.unknown.map((gap) => <li key={`${gap.name}|${gap.from}`}>{t("「{0}」在 {1} 到 {2} 之间有 {3} 天算不出来：缺{4}。", glossed(gap.name), gap.from, gap.to, gap.count, gap.inputs.join(t("、")))}</li>)}
                </ul>
              </details>
            ) : null}
          </div>
        </section>
      ))}
      {shared.length ? <ul className="formula-said">{shared.map((note) => <li key={note}>{note}</li>)}</ul> : null}
    </>
  );
}
