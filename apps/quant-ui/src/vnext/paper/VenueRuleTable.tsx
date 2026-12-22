import { formatPercent } from "../../utils/format";
import type { VenueRuleRow } from "./venueRules";

function state({ enforced, reading }: VenueRuleRow): { text: string; tone?: string } {
  if (enforced === false) return { text: "没有执行", tone: "danger" };
  if (enforced === null) return { text: "未知", tone: "warning" };
  if (reading.kind === "per_order") return { text: "逐笔检查", tone: "control" };
  if (reading.kind === "unmeasured") return { text: "未测量", tone: "warning" };
  if (reading.used !== null && reading.used > 1) return { text: "超过上限", tone: "danger" };
  return reading.used !== null && reading.used >= 0.8 ? { text: "接近上限", tone: "warning" } : { text: "在限额内" };
}

export function VenueRuleTable({ rows }: { rows: VenueRuleRow[] }): JSX.Element {
  return (
    <div className="atlas-scroll-x">
      <table className="atlas-grid paper-limits" aria-label="纸面账户限额">
        <thead><tr><th scope="col">限额</th><th scope="col" className="num">上限</th><th scope="col" className="num">当前</th><th scope="col">状态</th></tr></thead>
        <tbody>
          {rows.map((row) => {
            const { text, tone } = state(row);
            return (
              <tr key={row.rule.id}>
                <td><strong>{row.rule.name}</strong><small>{row.rule.description}</small></td>
                <td className="num">{row.limit}{row.limitFromAccount || row.rule.threshold === null ? null : <small>代码默认值</small>}</td>
                <td className="num">{row.reading.kind === "measured" ? <>{formatPercent(row.reading.value)}{row.reading.used === null ? null : <small>已用 {formatPercent(row.reading.used, 0)}</small>}</> : "—"}</td>
                <td><span className="atlas-chip" data-tone={tone}>{text}</span>{row.reading.kind === "unmeasured" ? <small>{row.reading.reason}</small> : null}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
