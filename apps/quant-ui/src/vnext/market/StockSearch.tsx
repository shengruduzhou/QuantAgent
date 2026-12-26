import { useState, type FormEvent } from "react";
import type { GlobalSearchResult } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { t } from "../../i18n";

/** Finds one stock by its code or its name. A full code is taken as it is, anything else is looked up. */
export function StockSearch({ symbol, onPick }: { symbol: string; onPick: (symbol: string) => void }): JSX.Element {
  const [input, setInput] = useState(symbol);
  const [term, setTerm] = useState("");
  const [shown, setShown] = useState(symbol);
  if (shown !== symbol) { // chosen elsewhere: a link, the back button
    setShown(symbol);
    setInput(symbol);
    setTerm("");
  }
  const matches = useApi<GlobalSearchResult>(["stock-search", term], term.length > 1 ? "/search" : null, { q: term, limit: 12 }, { staleTime: 60_000 });
  const found = matches.data?.data?.groups?.find((group) => group.type === "stock")?.items ?? [];
  const open = (next: string): void => {
    setTerm("");
    setInput(next);
    onPick(next);
  };
  const submit = (event: FormEvent): void => {
    event.preventDefault();
    const value = input.trim();
    if (/^\d{6}\.(SH|SZ|BJ)$/i.test(value)) open(value.toUpperCase());
    else if (value) setTerm(value);
  };
  return (
    <>
      <form className="market-controls" onSubmit={submit}>
        <label className="atlas-field"><span>{t("证券代码或名称")}</span><input value={input} onChange={(event) => setInput(event.target.value)} placeholder={t("600519.SH 或 贵州茅台")} autoComplete="off" /></label>
        <button type="submit" className="atlas-action" data-variant="primary">{t("查询")}</button>
      </form>
      {!term ? null : found.length
        ? <div className="atlas-row" role="group" aria-label={t("匹配的股票")}>{found.map((item) => <button type="button" className="atlas-action" key={item.id} onClick={() => open(item.id)}>{item.label}</button>)}</div>
        : <p role={matches.error ? "alert" : "status"}>{matches.error?.message ?? (matches.isFetching ? t("正在搜索。") : t("没有找到「{0}」。", term))}</p>}
    </>
  );
}
