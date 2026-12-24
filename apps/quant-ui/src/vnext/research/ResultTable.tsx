import { useEffect, useRef, useState, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import type { StandingFields } from "../../api/types";
import { StandingChip } from "./standing";
import { t } from "../../i18n";

type Result = StandingFields & { id: string };

export interface Subject<T> {
  /** What the page describes: the linked result, else the first usable one. */
  subject: T | undefined;
  /** Results to list; withdrawn ones only on request, or when one is linked. */
  listed: T[];
  /** The id a link asked for when no such result exists. */
  missing: string | null;
  select: (id: string) => void;
  showWithdrawn: boolean;
  setShowWithdrawn: (shown: boolean) => void;
}

/**
 * The URL names the subject and nothing else does, so a link, the back button
 * and the page can never disagree. `params` lists the canonical parameter first,
 * then older names that saved tabs may still carry.
 */
export function useSubject<T extends Result>(
  results: T[] | undefined,
  params: [string, ...string[]],
  isDefault: (result: T) => boolean = () => true,
): Subject<T> {
  const [search, setSearch] = useSearchParams();
  const [asked, setAsked] = useState(false);
  const requested = params.map((name) => search.get(name)).find(Boolean) ?? null;
  const all = results ?? [];
  const linked = all.find((result) => result.id === requested);
  const showWithdrawn = asked || linked?.standing === "withdrawn";
  const usable = all.filter((result) => result.standing !== "withdrawn");
  const listed = showWithdrawn ? all : usable;
  const write = (id: string | null): void => setSearch((current) => {
    const next = new URLSearchParams(current);
    for (const name of params) next.delete(name);
    if (id) next.set(params[0], id);
    return next;
  }, { replace: true });
  return {
    // Listing withdrawn results must not make one of them the default.
    subject: linked ?? usable.find(isDefault) ?? usable[0] ?? listed[0],
    listed,
    missing: results && requested && !linked ? requested : null,
    select: write,
    showWithdrawn,
    setShowWithdrawn: (shown) => {
      setAsked(shown);
      if (!shown && linked?.standing === "withdrawn") write(null);
    },
  };
}

export interface ResultColumn<T> {
  header: string;
  cell: (result: T) => ReactNode;
  numeric?: boolean;
  /** A fact about the run (a count, a size), not a result: never struck through. */
  fact?: boolean;
}

/** The one list of results: verdict first, one subject at a time. */
export function ResultTable<T extends Result>({ label, results, columns, name, subjectId, onSelect }: {
  label: string;
  results: T[];
  columns: ResultColumn<T>[];
  name: (result: T) => ReactNode;
  subjectId: string | undefined;
  onSelect: (id: string) => void;
}): JSX.Element {
  const selected = useRef<HTMLTableRowElement>(null);
  // A linked result can sit far down the list, out of sight.
  useEffect(() => selected.current?.scrollIntoView?.({ block: "nearest" }), [subjectId]);
  return (
    <div className="atlas-scroll-x result-table">
      <table className="atlas-grid" aria-label={label}>
        <thead><tr><th scope="col">{t("结论")}</th><th scope="col">{t("名称")}</th>{columns.map((column) => <th scope="col" key={column.header} className={column.numeric ? "num" : undefined}>{column.header}</th>)}</tr></thead>
        <tbody>
          {results.map((result) => (
            <tr key={result.id} ref={result.id === subjectId ? selected : undefined} aria-selected={result.id === subjectId} data-withdrawn={result.standing === "withdrawn"} onClick={() => onSelect(result.id)}>
              <td><StandingChip result={result} /></td>
              <th scope="row"><button type="button" aria-pressed={result.id === subjectId} onClick={() => onSelect(result.id)}>{name(result)}</button></th>
              {columns.map((column) => <td key={column.header} className={column.numeric ? "num" : undefined} data-fact={column.fact}>{column.cell(result)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
