import { useCallback } from "react";
import { useQueries, type UseQueryResult } from "@tanstack/react-query";
import { apiGet } from "../../api/client";
import type { ApiResponse } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { formatNumber } from "../../utils/format";
import { DataTable } from "../workbench/DataTable";
import { glossed, useFormulaChoice, type FormulaInfo, type FormulaResult } from "./formulas";
import { t } from "../../i18n";

/** The newest signals listed, of all formulas that are on. */
const SIGNALS = 60;
/** Gaps of one formula named one by one. */
const GAPS = 6;

interface Computed { results: FormulaResult[]; waiting: number; failed: number }

/** The owner's formulas: which there are, which are on, and what they say of this stock. `held`: its history is on this machine. */
export function useFormulas(symbol: string, held: boolean): Computed & { files: FormulaInfo[]; chosen: string[]; toggle: (name: string) => void } {
  const files = useApi<FormulaInfo[]>(["market-formulas"], "/market/formulas", undefined, { staleTime: 60_000 }).data?.data ?? [];
  const [chosen, toggle] = useFormulaChoice();
  const on = held ? files.filter(({ name, computable }) => computable && chosen.includes(name)) : [];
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
  const refused = new Map<string, string[]>();
  for (const { name, computable, reason } of files) if (!computable) refused.set(reason ?? "", [...(refused.get(reason ?? "") ?? []), name]);
  return (
    <div className="formula-picker" role="group" aria-label={t("我的指标")}>
      <b>{t("我的指标")}</b>
      {files.filter(({ computable }) => computable).map(({ name, ownerTitle }) => (
        <button key={name} type="button" className="atlas-action" aria-pressed={chosen.includes(name)} disabled={!held} title={ownerTitle ?? undefined} onClick={() => toggle(name)}>{glossed(name)}</button>
      ))}
      <span aria-live="polite">{waiting ? t("正在计算 {0} 个指标", waiting) : failed ? t("{0} 个指标没有算出来", failed) : null}</span>
      <p>{t("信号要到当天收盘后才知道。这些信号能不能赚钱，还没有人检验过。")}</p>
      <p>{t("2026-05-19 以后的标记落在盲测期内：在这里看过，以后检验这些信号时这段日子就不能当作没看过的数据。")}</p>
      {held ? null : <p>{t("本机没有这只股票的历史日线，指标算不了。")}</p>}
      {[...refused].map(([reason, names]) => <p key={reason}>{t("{0}：{1}", names.map(glossed).join(t("、")), reason)}</p>)}
    </div>
  );
}

/** What each formula that is on gives for the last day, what it cannot say, and the newest signals of all of them. */
export function FormulaResults({ results }: { results: FormulaResult[] }): JSX.Element | null {
  if (!results.length) return null;
  // A sentence that two formulas share is said once.
  const all = results.flatMap(({ notes }) => notes);
  const shared = [...new Set(all.filter((note, index) => all.indexOf(note) !== index))];
  const signals = results.flatMap((result) => result.signals.map((signal) => ({ ...signal, formula: result.name })))
    .sort((a, b) => b.date.localeCompare(a.date)).slice(0, SIGNALS);
  return (
    <>
      <section className="atlas-surface" aria-labelledby="signals-title">
        <header className="atlas-surface-header"><h2 id="signals-title">{t("最近的信号")}</h2><small>{t("按公式自己的标记，新的在前")}</small></header>
        <div className="atlas-surface-body">
          {signals.length ? (
            <DataTable
              label={t("最近的信号")} rows={signals} height="list" rowKey={(row) => `${row.date}|${row.formula}|${row.ownerWord}`}
              columns={[
                { header: t("日期"), cell: (row) => row.date, short: true },
                { header: t("信号"), cell: (row) => glossed(row.ownerWord) },
                { header: t("出自指标"), cell: (row) => glossed(row.formula) },
                { header: t("当天收盘（前复权）"), cell: (row) => formatNumber(row.close), numeric: true },
              ]}
            />
          ) : <p>{t("打开的指标在这只股票上没有给出过信号。")}</p>}
        </div>
      </section>
      {results.map((result) => (
        <section key={result.name} className="atlas-surface" aria-label={result.name}>
          <header className="atlas-surface-header"><h2>{glossed(result.name)}</h2><small>{t("{0} 的数值", result.lastDay)}</small></header>
          <div className="atlas-surface-body">
            {result.ownerTitle ? <p className="formula-hint">{result.ownerTitle}</p> : null}
            <dl className="atlas-facts formula-outputs">{result.outputs.map(({ name, value }) => <div key={name}><dt>{glossed(name)}</dt><dd>{value === null ? "—" : formatNumber(value)}</dd></div>)}</dl>
            {result.ownerCaptions.map((caption) => <p key={caption} className="formula-hint">{caption}</p>)}
            {result.unknown.length || result.notes.some((note) => !shared.includes(note)) ? (
              <ul className="formula-said">
                {result.unknown.slice(0, GAPS).map((gap) => <li key={gap.name}>{t("「{0}」在 {1} 到 {2} 之间有 {3} 天算不出来：缺{4}。", glossed(gap.name), gap.from, gap.to, gap.count, gap.inputs.join(t("、")))}</li>)}
                {result.unknown.length > GAPS ? <li>{t("另有 {0} 项也有算不出来的日子。", result.unknown.length - GAPS)}</li> : null}
                {result.notes.filter((note) => !shared.includes(note)).map((note) => <li key={note}>{note}</li>)}
              </ul>
            ) : null}
          </div>
        </section>
      ))}
      {shared.length ? <ul className="formula-said">{shared.map((note) => <li key={note}>{note}</li>)}</ul> : null}
    </>
  );
}
