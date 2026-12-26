import { useState, type ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import type { StandingFields } from "../../api/types";
import { DataTable, type Column } from "../workbench/DataTable";
import { CHOSEN } from "./chosen";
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

/** What a page shows of the chosen result, with the reason when it is withdrawn. A press in the list leads here. */
export function Chosen({ children }: { children: ReactNode }): JSX.Element {
  return <div id={CHOSEN} className="atlas-stack" role="group" aria-label={t("选中的结果")}>{children}</div>;
}

/** The one list of results: what it is, its verdict, then its figures. */
export function ResultTable<T extends Result>({ label, results, columns, name, note, subjectId, onSelect }: {
  label: string;
  results: T[];
  columns: Array<Column<T>>;
  name: (result: T) => ReactNode;
  note?: (result: T) => ReactNode;
  subjectId: string | undefined;
  onSelect: (id: string) => void;
}): JSX.Element {
  return (
    <DataTable
      label={label} rows={results} rowKey={({ id }) => id} note={note} selected={subjectId} onSelect={onSelect} opens={CHOSEN} height="list"
      withdrawn={({ standing }) => standing === "withdrawn"}
      columns={[{ header: t("名称"), cell: name }, { header: t("结论"), short: true, cell: (result) => <StandingChip result={result} /> }, ...columns]}
    />
  );
}
