import { useState, type ReactNode } from "react";
import { formatNumber } from "../../utils/format";
import { DataTable } from "../workbench/DataTable";
import { glossed, type FormulaResult, type Side } from "./formulas";
import { signalRows, type SignalRow } from "./signals";
import { t } from "../../i18n";

/** Rows shown at first, and added by each press for more. */
const PAGE = 20;
const SIDES: Record<Side, string> = { buy: t("买"), sell: t("卖"), state: t("状态") };

const when = ({ first, last, days }: SignalRow): string =>
  days === 1 ? last : t("{0} → {1}，{2} 天", first, first.slice(0, 4) === last.slice(0, 4) ? last.slice(5) : last, days);

/** The close of a row's day, or of the first and last day of a run. */
const closes = ({ days }: SignalRow, first: number | null, last: number | null): ReactNode => days === 1 ? formatNumber(first)
  : <span className="signal-closes"><span>{t("首日收盘 {0}", formatNumber(first))}</span><span>{t("末日收盘 {0}", formatNumber(last))}</span></span>;

/** `traded`: the close of a day as it traded, beside the adjusted one of the bars; without it the bars are not adjusted. */
export function SignalTable({ results, onPick, traded }: { results: FormulaResult[]; onPick?: (date: string) => void; traded?: (date: string) => number | null }): JSX.Element {
  const [year, setYear] = useState("");
  const [formula, setFormula] = useState("");
  const [side, setSide] = useState("");
  const [shown, setShown] = useState(PAGE);
  const all = signalRows(results);
  const chosen = results.some(({ name }) => name === formula) ? formula : "";
  const years = [...new Set(all.map(({ first }) => first.slice(0, 4)))].sort().reverse();
  const inYear = years.includes(year) ? year : "";
  const rows = all.filter((row) => (!chosen || row.formula === chosen) && (!side || row.sides.includes(side as Side)) && (!inYear || row.first.startsWith(inYear)));
  return (
    <section className="atlas-surface signal-table" aria-labelledby="signals-title">
      <header className="atlas-surface-header"><h2 id="signals-title">{t("最近的信号")}</h2><small>{t("按公式自己的标记，新的在前")}</small></header>
      <div className="atlas-surface-body">
        <p className="kline-proof">{t("这些信号能不能赚钱，还没有人检验过。带“回测”二字的是公式自己的标记，不是回测结果。")}</p>
        <div className="signal-filters">
          <label className="atlas-field">{t("出自指标")}
            <select value={chosen} onChange={(event) => { setFormula(event.target.value); setShown(PAGE); }}>
              <option value="">{t("全部指标")}</option>
              {results.map(({ name }) => <option key={name} value={name}>{glossed(name)}</option>)}
            </select>
          </label>
          <label className="atlas-field">{t("方向")}
            <select value={side} onChange={(event) => { setSide(event.target.value); setShown(PAGE); }}>
              <option value="">{t("全部方向")}</option>
              {Object.entries(SIDES).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
            </select>
          </label>
          <label className="atlas-field">{t("年份")}
            <select value={inYear} onChange={(event) => { setYear(event.target.value); setShown(PAGE); }}>
              <option value="">{t("全部年份")}</option>
              {years.map((one) => <option key={one} value={one}>{one}</option>)}
            </select>
          </label>
        </div>
        {rows.length ? (
          <DataTable
            label={t("最近的信号")} rows={rows.slice(0, shown)} rowKey={(row) => `${row.formula}|${row.first}|${row.last}`}
            onSelect={onPick ? (key) => onPick(key.split("|")[1]) : undefined}
            columns={[
              { header: t("日期"), cell: when, short: true },
              { header: t("方向"), cell: (row) => row.sides.map((one) => <span key={one} className="signal-side" data-side={one}>{SIDES[one]}</span>), short: true },
              { header: t("信号"), cell: (row) => row.words.map(glossed).join(" · ") },
              { header: t("出自指标"), cell: (row) => glossed(row.formula) },
              { header: traded ? t("收盘（前复权）") : t("收盘"), numeric: true, cell: (row) => closes(row, row.close, row.lastClose) },
              ...(traded ? [{ header: t("收盘（不复权）"), numeric: true, cell: (row: SignalRow) => closes(row, traded(row.first), traded(row.last)) }] : []),
            ]}
          />
        ) : <p>{all.length ? t("没有符合条件的信号。") : t("打开的指标在这只股票上没有给出过信号。")}</p>}
        {rows.length > shown ? <button type="button" className="atlas-action" onClick={() => setShown(shown + PAGE)}>{t("显示更多（还有 {0} 行）", rows.length - shown)}</button> : null}
      </div>
    </section>
  );
}
