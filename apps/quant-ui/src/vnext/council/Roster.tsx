import type { CouncilRole, CouncilRoster, CouncilVerdict } from "../../api/types";
import { StateView } from "../../components/StateView";
import { useApi } from "../../hooks/useApi";
import { formatPercent } from "../../utils/format";
import { DataTable, type Column } from "../workbench/DataTable";
import { PHASES, THRESHOLDS, VERDICT } from "./protocol";
import { t } from "../../i18n";

const COLUMNS: Array<Column<CouncilRole>> = [
  { header: t("智能体"), short: true, cell: ({ label }) => label },
  { header: t("审查阶段"), minor: true, short: true, cell: ({ id }) => PHASES.find(({ roleIds }) => (roleIds as readonly string[]).includes(id))?.label },
  { header: t("查什么"), cell: ({ domain }) => domain },
  { header: t("可以否决"), cell: ({ veto, vetoScope }) => (veto ? vetoScope : t("没有否决权")) },
];

/** What follows from a verdict: the order in which services/council.py decides. */
const CONSEQUENCES: Array<[CouncilVerdict, string]> = [
  ["blocked", t("有一个就不能晋级。")],
  ["unknown", t("不算通过。补齐依据之前不能晋级。")],
  ["warn", t("可以交人工复核，要逐项确认。")],
  ["pass", t("全部通过，晋级还要人工复核。")],
];

const PERCENT = ["maxDrawdown", "maxTurnover"];

/** The bars every result has to clear. */
export function Thresholds({ values }: { values: Record<string, number> }): JSX.Element {
  return (
    <DataTable
      label={t("晋级标准")} rows={Object.entries(values)} rowKey={([key]) => key} cards={false}
      columns={[
        { header: t("检查"), cell: ([key]) => THRESHOLDS[key] ?? key },
        { header: t("要求"), numeric: true, cell: ([key, value]) => (PERCENT.includes(key) ? formatPercent(value, 0) : value) },
      ]}
    />
  );
}

export const vetoes = (roles: CouncilRole[]): string => (roles.every(({ veto }) => veto)
  ? t("{0} 个，都有否决权", roles.length)
  : t("{0} 个，{1} 个有否决权", roles.length, roles.filter(({ veto }) => veto).length));

/** Who checks what, and by which rules: what the page has to say while there is nothing to review. */
export function Roster(): JSX.Element {
  const query = useApi<CouncilRoster>(["council-roster"], "/council/roster");
  const roster = query.data?.data;
  if (!roster) return <StateView state={query.error ? "error" : "loading"} title={query.error ? t("读不到智能体名单") : undefined} detail={query.error?.message ?? t("正在读取智能体名单。")} />;
  return (
    <div className="atlas-split">
      <section className="atlas-surface" aria-labelledby="council-roster-title">
        <header className="atlas-surface-header"><h2 id="council-roster-title">{t("议事会的智能体")}</h2><small>{vetoes(roster.roles)}</small></header>
        <DataTable label={t("议事会的智能体")} rows={roster.roles} rowKey={({ id }) => id} columns={COLUMNS} />
      </section>
      <aside className="atlas-stack">
        <section className="atlas-surface" aria-label={t("怎么裁决")}>
          <header className="atlas-surface-header"><h2>{t("怎么裁决")}</h2></header>
          <div className="atlas-surface-body">
            <p>{t("每个智能体都是写在代码里的固定规则，只读运行留下的文件，不使用语言模型。每条裁决都写明依据的数字。")}</p>
            <ul className="issue-list">
              {CONSEQUENCES.map(([verdict, consequence]) => <li key={verdict}><span className="atlas-chip" data-tone={VERDICT[verdict].tone}>{VERDICT[verdict].label}</span> {consequence}</li>)}
            </ul>
          </div>
        </section>
        <section className="atlas-surface" aria-label={t("晋级标准")}>
          <header className="atlas-surface-header"><h2>{t("晋级标准")}</h2></header>
          <Thresholds values={roster.thresholds} />
        </section>
      </aside>
    </div>
  );
}
