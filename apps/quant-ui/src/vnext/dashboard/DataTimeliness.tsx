import { Link } from "react-router-dom";
import type { DatasetHealth, DatasetStatus, Deadline, HealthFinding } from "../../api/operations";
import { DATASET, DEADLINE } from "../operations/labels";
import { useOpened } from "../workbench/bring";
import { DataTable } from "../workbench/DataTable";
import { Path } from "../workbench/parts";
import { t } from "../../i18n";

const WORST_FIRST: DatasetStatus[] = ["stale", "late", "unknown", "current", "snapshot"];

export const worstFirst = (datasets: DatasetHealth[]): DatasetHealth[] =>
  [...datasets].sort((left, right) => WORST_FIRST.indexOf(left.status) - WORST_FIRST.indexOf(right.status));

/** What the healthcheck still holds against a dataset. Its state only says how far it reaches. */
export const openFindings = ({ checks }: DatasetHealth, findings: HealthFinding[]): HealthFinding[] => findings.filter(({ id }) => checks.includes(id));

/** How far a dataset reaches, and how many checks of the healthcheck still speak against what is in it. */
export function DatasetState({ status, findings }: { status: DatasetStatus; findings: HealthFinding[] }): JSX.Element {
  const failed = findings.filter(({ state }) => state === "failed").length;
  const warned = findings.length - failed;
  return (
    <>
      <span className="ops-state" data-tone={DATASET[status].tone}>{DATASET[status].label}</span>
      {failed ? <small className="ops-state" data-tone="danger">{t("{0} 项检查失败", failed)}</small> : null}
      {warned ? <small className="ops-state" data-tone="warning">{t("{0} 项提醒", warned)}</small> : null}
    </>
  );
}

/** Each name opens the dataset on the data page; there `selected` marks it, and `opens` names the block that shows it.
 *  `findings` are those of the healthcheck. */
export function DatasetFreshness({ datasets, findings, selected, opens, title = t("数据新鲜度"), note }: { datasets: DatasetHealth[]; findings: HealthFinding[]; selected?: string; opens?: string; title?: string; note?: string }): JSX.Element {
  const pressed = useOpened(opens, selected);
  return (
    <section className="atlas-surface" aria-labelledby="ops-data-title">
      <header className="atlas-surface-header"><h2 id="ops-data-title">{title}</h2>{note ? <small>{note}</small> : null}</header>
      <DataTable
        label={title} rows={worstFirst(datasets)} rowKey={({ id }) => id} note={({ detail, sourcePath }) => [sourcePath ? "" : t("没有文件"), detail].filter(Boolean).join(" · ")} selected={selected} height={opens ? "page" : undefined}
        columns={[
          { header: t("数据"), cell: ({ id, label, sourcePath }) => <Link to={`/runtime?view=data&dataset=${id}`} title={sourcePath ?? undefined} aria-current={id === selected || undefined} onClick={(event) => pressed(id, event.currentTarget)}>{label}</Link> },
          { header: t("用于"), minor: true, cell: ({ feeds }) => feeds },
          { header: t("覆盖到"), short: true, cell: ({ coveredThrough }) => coveredThrough ?? t("未知") },
          { header: t("状态"), short: true, cell: (dataset) => <DatasetState status={dataset.status} findings={openFindings(dataset, findings)} /> },
        ]}
      />
    </section>
  );
}

function remaining(deadline: Deadline): string {
  if (deadline.sessionsLeft === null) return t("剩余时间未知");
  if (deadline.status === "expired") return t("已经过期");
  return t("还剩 {0} 个交易日（{1} 天）", deadline.sessionsLeft, deadline.daysLeft);
}

export function Deadlines({ deadlines }: { deadlines: Deadline[] }): JSX.Element {
  return (
    <section className="atlas-surface" aria-labelledby="ops-deadline-title">
      <header className="atlas-surface-header"><h2 id="ops-deadline-title">{t("硬性截止日")}</h2></header>
      <ul className="ops-deadlines">
        {deadlines.map((item) => {
          const state = DEADLINE[item.status];
          return (
            <li key={item.id}>
              <div><strong>{item.label}</strong><b className="atlas-figure small">{item.date ?? t("未知")}</b></div>
              <p><span className="ops-state" data-tone={state.tone}>{state.label}</span> {remaining(item)}</p>
              {item.status === "ok" ? null : <p>{item.consequence}<br />{item.action}</p>}
              {item.sourcePath ? <Path>{item.sourcePath}</Path> : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}
