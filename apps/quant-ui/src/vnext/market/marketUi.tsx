import type { ReactNode } from "react";
import { CloudSlash } from "@phosphor-icons/react";
import type { UseQueryResult } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import type { ApiResponse } from "../../api/types";
import { StateView } from "../../components/StateView";
import { formatCompact } from "../../utils/format";
import { ActionableState } from "../workbench/InstitutionalWorkbench";
import { t } from "../../i18n";

export function money(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? formatCompact(value) : "—";
}

export function percentPoints(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? `${value >= 0 ? "+" : ""}${value.toFixed(2)}%` : "—";
}

export function dateFromMs(value: unknown): string {
  const date = new Date(typeof value === "number" ? value : Number.NaN);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleDateString("en-CA", { timeZone: "Asia/Shanghai" });
}

export function timeFromMs(value: unknown): string {
  const date = new Date(typeof value === "number" && value > 0 ? value : Number.NaN);
  return Number.isNaN(date.getTime()) ? t("时间未知") : date.toLocaleString("sv-SE", { timeZone: "Asia/Shanghai", dateStyle: "short", timeStyle: "short" });
}

/** A count is only a count when the source answered; otherwise it is absent. */
export function countOf(items: unknown[] | undefined | null): string {
  return items ? String(items.length) : "—";
}

/** The API's own explanation instead of zeros when the source has no data. */
export function SourceState({ query, empty }: { query: UseQueryResult<ApiResponse<unknown>, Error>; empty: string }): JSX.Element {
  const navigate = useNavigate();
  if (query.isPending) return <StateView state="loading" detail={t("正在读取同花顺数据。")} />;
  const issues = query.data?.issues ?? [];
  const reason = query.error?.message ?? issues.map((issue) => issue.message).join(t("；"));
  const next = issues.some(({ code }) => code === "source_not_connected")
    ? { label: t("填写密钥"), onClick: () => navigate("/settings") }
    : { label: t("重新读取"), onClick: () => void query.refetch() };
  return <ActionableState icon={CloudSlash} tone="warning" title={t("没有取到数据")} detail={reason || empty} primary={next} />;
}

export function MarketPanel({ title, note, children }: { title: string; note?: string; children: ReactNode }): JSX.Element {
  return (
    <section className="atlas-surface">
      <header className="atlas-surface-header"><h2>{title}</h2>{note ? <small>{note}</small> : null}</header>
      <div className="atlas-surface-body">{children}</div>
    </section>
  );
}

export type Cell = string | { text: string; change: unknown };

/** `change` cells are price returns, the only place market colours apply. */
export function DataTable({ label, headers, rows, numeric = [] }: { label: string; headers: string[]; rows: Cell[][]; numeric?: number[] }): JSX.Element {
  return (
    <div className="atlas-scroll-x market-table" tabIndex={0} role="group" aria-label={label}>
      <table className="atlas-grid">
        <thead><tr>{headers.map((header, index) => <th scope="col" key={header} className={numeric.includes(index) ? "num" : undefined}>{header}</th>)}</tr></thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr key={rowIndex}>
              {row.map((cell, index) => {
                if (typeof cell === "string") return <td key={index} className={numeric.includes(index) ? "num" : undefined}>{cell}</td>;
                const direction = typeof cell.change === "number" && cell.change !== 0 ? (cell.change > 0 ? "up" : "down") : undefined;
                return <td key={index} className="num" data-market={direction}>{cell.text}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
