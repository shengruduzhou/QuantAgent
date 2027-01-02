import { Fragment, useCallback, useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { useOpened } from "./bring";
import { reveal } from "./reveal";

/** Narrower than this is a phone, or a side column: every row is a card, a name and then its values with their labels. */
const NARROW = 600;

export interface Column<Row> {
  header: ReactNode;
  cell: (row: Row) => ReactNode;
  /** A figure to compare down the column. */
  numeric?: boolean;
  /** Fits on one line and stays there: a time, a state. */
  short?: boolean;
  /** Gives up its column first: the value moves under the name of its row when the table does not fit. */
  minor?: boolean;
  /** A count or a size, not a result: stays as it is when the result is withdrawn. */
  fact?: boolean;
  /** Stands before the name, which still names the row: a place in a ranking. */
  ahead?: boolean;
}

interface Fit {
  width: number;
  /** What the table with all its columns asked for when it did not fit. */
  needs: number;
  scrolls: boolean;
  /** Something is left to see on the right. */
  more: boolean;
}

function fitOf(box: HTMLElement, last: Fit): Fit {
  const { clientWidth: width, scrollWidth, scrollLeft } = box;
  const folded = last.needs > last.width;
  const next = {
    width,
    needs: folded ? last.needs : scrollWidth > width + 1 ? scrollWidth : 0,
    scrolls: scrollWidth > width + 1 || box.scrollHeight > box.clientHeight + 1,
    more: scrollLeft + width < scrollWidth - 1,
  };
  return (Object.keys(next) as Array<keyof Fit>).every((key) => next[key] === last[key]) ? last : next;
}

/** The one table. It asks how wide it is itself, so a side column, a split screen and a phone all get a form that fits. */
export function DataTable<Row>({ label, rows, rowKey, columns, note, below, card, selected, onSelect, opens, withdrawn, height, cards = true }: {
  label: string;
  rows: readonly Row[];
  rowKey: (row: Row, index: number) => string;
  /** The first one names the row. */
  columns: Array<Column<Row>>;
  /** A second line under the name. */
  note?: (row: Row) => ReactNode;
  /** What is opened under one row, over the whole width; nothing for the others. */
  below?: (row: Row) => ReactNode;
  /** A card of its own in place of the name and the labelled values, on a narrow pane. */
  card?: (row: Row) => ReactNode;
  selected?: string;
  /** Makes rows choosable: by the name for the keyboard, anywhere in the row for the mouse. */
  onSelect?: (key: string) => void;
  /** The id of the block that shows the chosen row. A press leads there when it is out of sight. */
  opens?: string;
  withdrawn?: (row: Row) => boolean;
  /** A long list scrolls in its own box: a short one, or one that fills the page. "free": no box; the head stays at the top of the page. */
  height?: "list" | "page" | "free";
  /** Off for a few short columns, and for figures compared in both directions: they stay a table on a phone. */
  cards?: boolean;
}): JSX.Element {
  const box = useRef<HTMLDivElement>(null);
  const [fit, setFit] = useState<Fit>({ width: Infinity, needs: 0, scrolls: false, more: false });
  const narrow = fit.width < NARROW;
  const stacked = cards && narrow;
  const [name, ...others] = columns;
  const folded = !stacked && (narrow || fit.needs > fit.width) ? others.filter(({ minor }) => minor) : [];
  const shown = others.filter((column) => !folded.includes(column));
  const compared = shown.filter(({ numeric }) => numeric).length > 1; // on a card, figures stand side by side; a single one is a line like the others
  const pressed = useOpened(opens, selected);

  const measure = useCallback(() => {
    const frame = box.current;
    if (frame?.clientWidth) setFit((last) => fitOf(frame, last)); // no width: inside a closed <details>
  }, []);
  useLayoutEffect(() => {
    measure();
    const observer = new ResizeObserver(measure);
    for (const element of [box.current, box.current?.firstElementChild]) if (element) observer.observe(element);
    return () => observer.disconnect();
  }, [measure, stacked]);
  // A linked row can sit far down the list.
  useLayoutEffect(() => reveal(box.current, box.current?.querySelector<HTMLElement>("[data-selected]")), [selected, stacked]);

  const nameOf = (row: Row, key: string): JSX.Element => {
    const second = note?.(row);
    return (
      <>
        {onSelect ? <button type="button" aria-pressed={key === selected}>{name.cell(row)}</button> : name.cell(row)}
        {second ? <>{" "}<small>{second}</small></> : null}
        {folded.length ? <>{" "}<small>{folded.map((column, index) => <span key={index}>{column.header} {column.cell(row)}</span>)}</small></> : null}
      </>
    );
  };
  // A click on the button reaches the row, so the row is the one place that listens. A link in a row leads elsewhere and chooses nothing:
  // the choice is written into the address, and would take the reader straight back.
  const state = (row: Row, key: string) => ({
    "data-selected": key === selected || undefined,
    "data-withdrawn": withdrawn?.(row) || undefined,
    onClick: onSelect ? (event: MouseEvent) => {
      if ((event.target as Element).closest("a[href], details")) return; // a link leads elsewhere, a fold only opens
      onSelect(key);
      pressed(key, event.currentTarget);
    } : undefined,
  });

  return (
    // Focusable only while it scrolls: the keyboard needs it then, and it would be one more stop otherwise.
    <div ref={box} className="data-table" data-height={height} data-more={fit.more || undefined} data-wide={(height === "free" && fit.scrolls) || undefined} onScroll={measure} {...(fit.scrolls ? { tabIndex: 0, role: "group", "aria-label": label } : {})}>
      {stacked ? (
        <ul aria-label={label}>
          {rows.map((row, index) => {
            const key = rowKey(row, index);
            return (
              <li key={key} {...state(row, key)}>
                {card ? card(row) : (<><div>{nameOf(row, key)}</div>
                <dl>
                  {shown.map((column, at) => {
                    const value = column.cell(row);
                    return value === "" || value === null || value === undefined ? null
                      : <div key={at}><dt>{column.header}</dt><dd className={column.numeric && compared ? "num" : undefined} data-fact={column.fact}>{value}</dd></div>;
                  })}
                </dl></>)}
                {below?.(row)}
              </li>
            );
          })}
        </ul>
      ) : (
        <table aria-label={label}>
          <thead><tr>{[...shown.filter(({ ahead }) => ahead), name, ...shown.filter(({ ahead }) => !ahead)].map((column, index) => <th scope="col" key={index} className={column.numeric ? "num" : undefined}>{column.header}</th>)}</tr></thead>
          <tbody>
            {rows.map((row, index) => {
              const key = rowKey(row, index);
              const opened = below?.(row);
              const cell = (column: Column<Row>, at: number): JSX.Element => <td key={at} className={column.numeric ? "num" : column.short ? "short" : undefined} data-fact={column.fact}>{column.cell(row)}</td>;
              return (<Fragment key={key}>
                <tr {...state(row, key)} aria-selected={onSelect ? key === selected : undefined}>
                  {shown.filter(({ ahead }) => ahead).map(cell)}
                  <th scope="row" className={name.short ? "short" : undefined}>{nameOf(row, key)}</th>
                  {shown.filter(({ ahead }) => !ahead).map(cell)}
                </tr>
                {opened ? <tr><td colSpan={shown.length + 1}>{opened}</td></tr> : null}
              </Fragment>);
            })}
          </tbody>
        </table>
      )}
    </div>
  );
}
