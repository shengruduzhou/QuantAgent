import { formatPercent } from "../../utils/format";
import { ScrollTable } from "../workbench/parts";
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
    <ScrollTable label={t("纸面账户限额")}>
      <thead><tr><th scope="col">{t("限额")}</th><th scope="col" className="num">{t("上限")}</th><th scope="col" className="num">{t("当前")}</th><th scope="col">{t("状态")}</th></tr></thead>
      <tbody>
        {rows.map((row) => {
          const { text, tone } = state(row);
          return (
            <tr key={row.rule.id}>
              <td><strong>{row.rule.name}</strong><small>{row.rule.description}</small></td>
              <td className="num">{row.limit}{row.limitFromAccount || row.rule.threshold === null ? null : <small>{t("代码默认值")}</small>}</td>
              <td className="num">{row.reading.kind === "measured" ? <>{formatPercent(row.reading.value)}{row.reading.used === null ? null : <small>{t("已用 {0}", formatPercent(row.reading.used, 0))}</small>}</> : "—"}</td>
              <td><span className="atlas-chip" data-tone={tone}>{text}</span>{row.reading.kind === "unmeasured" ? <small>{row.reading.reason}</small> : null}</td>
            </tr>
          );
        })}
      </tbody>
    </ScrollTable>
  );
}
