import { useEffect, useState, type FormEvent } from "react";
import type { GlobalSearchResult } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { t } from "../../i18n";

const MOST = 12;
/** A code with its exchange. Anything shorter, 600519 or a name, is looked up. */
export const FULL_CODE = /^\d{6}\.(SH|SZ|BJ)$/i;
const unresolved = (symbol: string): string => (FULL_CODE.test(symbol) ? "" : symbol);

/** Finds one stock by its code or its name. A full code is taken as it is, anything else is looked up; the only match is
 *  taken too when it is exactly what was asked for. */
export function StockSearch({ symbol, onPick, onType }: { symbol: string; onPick: (symbol: string) => void; onType?: (text: string) => void }): JSX.Element {
  const [input, setInput] = useState(symbol);
  const [term, setTerm] = useState(unresolved(symbol)); // an address may hold what somebody would type
  const [shown, setShown] = useState(symbol);
  const [chosen, setChosen] = useState("");
  if (shown !== symbol) { // chosen elsewhere: a link, the back button
    setShown(symbol);
    setInput(symbol);
    setTerm(unresolved(symbol));
  }
  const short = term.length === 1; // the search needs two characters: nothing was asked
  const matches = useApi<GlobalSearchResult>(["stock-search", term], term.length > 1 ? "/search" : null, { q: term, limit: MOST + 1 }, { staleTime: 60_000 });
  const found = (term && matches.data?.data?.groups?.find((group) => group.type === "stock")?.items) || [];
  const [only] = found;
  const exact = found.length === 1 ? only : undefined; // one match is opened at once
  const more = t("只显示前 {0} 只，请输入更完整的名称或代码。", MOST);
  const open = (next: string, label = next): void => {
    setTerm("");
    setInput(next);
    setChosen(label);
    onPick(next);
  };
  useEffect(() => { if (exact) open(exact.id, exact.label); }, [exact?.id]); // eslint-disable-line react-hooks/exhaustive-deps
  const submit = (event: FormEvent): void => {
    event.preventDefault();
    const value = input.trim();
    if (FULL_CODE.test(value)) open(value.toUpperCase());
    else if (value) setTerm(value);
  };
  return (
    <>
      <form className="market-controls" onSubmit={submit}>
        <label className="atlas-field"><span>{t("证券代码或名称")}</span><input value={input} onChange={(event) => { setInput(event.target.value); onType?.(event.target.value); }} placeholder={t("600519 或 贵州茅台")} autoComplete="off" /></label>
        <button type="submit" className="atlas-action" data-variant="primary">{t("查询")}</button>
      </form>
      <p className="sr-only" role="status">{found.length > MOST ? more : found.length ? t("找到 {0} 只股票。", found.length) : !term && chosen ? t("已选择 {0}。", chosen) : ""}</p>
      {!term ? null : found.length
        ? <div className="atlas-row" role="group" aria-label={t("匹配的股票")}>{found.slice(0, MOST).map((item) => <button type="button" className="atlas-action" key={item.id} onClick={() => open(item.id, item.label)}>{item.label}{item.delisted ? <small>{t("已退市")}</small> : null}</button>)}{found.length > MOST ? <small>{more}</small> : null}</div>
        : short ? <p className="market-note" role="status"><span>{t("至少输入两个字符再查。")}</span>{FULL_CODE.test(symbol) ? <span>{t("下面显示的仍是 {0}。", symbol)}</span> : null}</p>
        : matches.error ? <p role="alert">{matches.error.message}</p>
        : matches.isFetching ? <p role="status">{t("正在搜索。")}</p>
          : <p className="market-note" role="status"><span>{t("没有找到「{0}」。", term)}</span>{FULL_CODE.test(symbol) ? <span>{t("下面显示的仍是 {0}。", symbol)}</span> : null}</p>}
    </>
  );
}
