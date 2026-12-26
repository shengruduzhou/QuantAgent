import { formatPercent } from "../../utils/format";
import { DataTable } from "../workbench/DataTable";
import type { VenueRuleRow } from "./venueRules";
import { t } from "../../i18n";

function state({ enforced, reading }: VenueRuleRow): { text: string; tone?: string } {
  if (enforced === false) return { text: t("没有执行"), tone: "danger" };
  if (enforced === null) return { text: t("未知"), tone: "warning" };
  if (reading.kind === "per_order") return { text: t("逐笔检查"), tone: "control" };
  if (reading.kind === "unmeasured") return { text: t("未测量"), tone: "warning" };
  if (reading.used !== null && reading.used > 1) return { text: t("超过上限"), tone: "danger" };
  return reading.used !== null && reading.used >= 0.8 ? { text: t("接近上限"), tone: "warning" } : { text: t("在限额内") };
}

export function VenueRuleTable({ rows }: { rows: VenueRuleRow[] }): JSX.Element {
  return (
    <DataTable
      label={t("纸面账户限额")} rows={rows} rowKey={({ rule }) => rule.id} note={({ rule }) => rule.description}
      columns={[
        { header: t("限额"), cell: ({ rule }) => rule.label },
        { header: t("状态"), cell: (row) => { const { text, tone } = state(row); return <><span className="atlas-chip" data-tone={tone}>{text}</span>{row.reading.kind === "unmeasured" ? <small>{row.reading.reason}</small> : null}</>; } },
        { header: t("上限"), numeric: true, cell: ({ limit, limitFromAccount, rule }) => <>{limit}{limitFromAccount || rule.threshold === null ? null : <small>{t("代码默认值")}</small>}</> },
        { header: t("当前"), numeric: true, cell: ({ reading }) => (reading.kind === "measured" ? <>{formatPercent(reading.value)}{reading.used === null ? null : <small>{t("已用 {0}", formatPercent(reading.used, 0))}</small>}{reading.note ? <small>{reading.note}</small> : null}</> : "—") },
      ]}
    />
  );
}
