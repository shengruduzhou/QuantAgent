import { Link } from "react-router-dom";
import type { DatasetHealth, DatasetStatus, Deadline } from "../../api/operations";
import { DATASET, DEADLINE } from "../operations/labels";

const WORST_FIRST: DatasetStatus[] = ["stale", "late", "unknown", "current", "snapshot"];

export const worstFirst = (datasets: DatasetHealth[]): DatasetHealth[] =>
  [...datasets].sort((left, right) => WORST_FIRST.indexOf(left.status) - WORST_FIRST.indexOf(right.status));

/** Each name opens the dataset on the data page; `selected` marks it there. */
export function DatasetFreshness({ datasets, selected }: { datasets: DatasetHealth[]; selected?: string }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="ops-data-title">
      <header className="atlas-surface-header"><h2 id="ops-data-title">数据新鲜度</h2></header>
      <div className="atlas-scroll-x" tabIndex={0} role="group" aria-label="数据新鲜度表格">
        <table className="atlas-grid ops-table">
          <thead><tr><th scope="col">数据</th><th scope="col">用于</th><th scope="col" className="num">覆盖到</th><th scope="col">状态</th></tr></thead>
          <tbody>
            {worstFirst(datasets).map((item) => {
              const state = DATASET[item.status];
              return (
                <tr key={item.id} data-selected={item.id === selected || undefined}>
                  <th scope="row"><Link to={`/runtime?view=data&dataset=${item.id}`} aria-current={item.id === selected || undefined}>{item.label}</Link><code title={item.sourcePath ?? undefined}>{item.sourcePath ?? "没有文件"}</code></th>
                  <td>{item.feeds}</td>
                  <td className="num">{item.coveredThrough ?? "未知"}</td>
                  <td><span className="ops-state" data-tone={state.tone}>{state.label}</span>{item.status === "current" ? null : <small>{item.detail}</small>}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function remaining(deadline: Deadline): string {
  if (deadline.sessionsLeft === null) return "剩余时间未知";
  if (deadline.status === "expired") return "已经过期";
  return `还剩 ${deadline.sessionsLeft} 个交易日（${deadline.daysLeft} 天）`;
}

export function Deadlines({ deadlines }: { deadlines: Deadline[] }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="ops-deadline-title">
      <header className="atlas-surface-header"><h2 id="ops-deadline-title">硬性截止日</h2></header>
      <ul className="ops-deadlines">
        {deadlines.map((item) => {
          const state = DEADLINE[item.status];
          return (
            <li key={item.id}>
              <div><strong>{item.label}</strong><b className="atlas-figure small">{item.date ?? "未知"}</b></div>
              <p><span className="ops-state" data-tone={state.tone}>{state.label}</span>{remaining(item)}</p>
              {item.status === "ok" ? null : <p>{item.consequence}<br />{item.action}</p>}
              {item.sourcePath ? <code>{item.sourcePath}</code> : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
