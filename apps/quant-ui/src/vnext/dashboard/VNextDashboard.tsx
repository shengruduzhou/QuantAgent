import { ArrowDown, ArrowUp, SlidersHorizontal } from "@phosphor-icons/react";
import { useState, type ReactNode } from "react";
import { useLocation, useSearchParams } from "react-router-dom";
import { useOperationsHealth, type OperationsHealthView } from "../../hooks/useOperationsHealth";
import { locale, t } from "../../i18n";
import { CouncilCard, HybridModel, Machine, PaperCard, RecentRuns, Schedule } from "./Cards";
import { DatasetFreshness, Deadlines } from "./DataTimeliness";
import { HybridLine } from "./HybridLine";
import { KpiRow } from "./KpiRow";
import { useLayout, type Column } from "./layout";
import { MarketToday } from "./MarketToday";
import { BlindTestBrief, OpenDecisions } from "./OwnerPanels";
import { PipelineHealthPanel } from "./PipelineHealthPanel";
import { ResearchState } from "./ResearchState";

interface PanelSpec { id: string; column: Column; title: string; show: (operations: OperationsHealthView) => ReactNode }

const PANELS: PanelSpec[] = [
  { id: "market", column: "main", title: t("市场"), show: () => <MarketToday link={["/market-intelligence", t("市场情报")]} /> },
  { id: "research", column: "main", title: t("研究结论"), show: () => <ResearchState /> },
  { id: "data", column: "main", title: t("数据新鲜度"), show: ({ health }) => (health ? <DatasetFreshness datasets={health.datasets} findings={health.pipeline.healthcheck.findings} /> : null) },
  { id: "council", column: "main", title: t("决策议事会的智能体"), show: () => <CouncilCard /> },
  { id: "decisions", column: "side", title: t("等你决定"), show: () => <OpenDecisions /> },
  { id: "model", column: "side", title: t("混合模型"), show: () => <HybridModel /> },
  { id: "blind", column: "side", title: t("盲测"), show: () => <BlindTestBrief /> },
  { id: "deadlines", column: "side", title: t("硬性截止日"), show: ({ health }) => (health ? <Deadlines deadlines={health.deadlines} /> : null) },
  { id: "schedule", column: "side", title: t("定时任务"), show: () => <Schedule /> },
  { id: "paper", column: "side", title: t("纸面账户"), show: () => <PaperCard /> },
  { id: "jobs", column: "side", title: t("最近的任务"), show: () => <RecentRuns /> },
  { id: "machine", column: "side", title: t("本机负载"), show: () => <Machine /> },
];
const COLUMNS: Array<[Column, string]> = [["main", t("主栏")], ["side", t("侧栏")]];

/** The morning page: what is broken, what is true today, what to do next. The pipeline's state cannot be hidden. */
export function VNextDashboard(): JSX.Element {
  const operations = useOperationsHealth();
  const { layout, toggle, move, reset } = useLayout(PANELS);
  const [arranging, setArranging] = useState(false);
  const [search] = useSearchParams();
  const { hash } = useLocation();
  // Another page has sent the reader there: a stock's to its industry, the data page to a question.
  const shown = ({ id }: PanelSpec): boolean => !layout.hidden.includes(id) || (id === "market" && search.has("industry")) || (id === "decisions" && hash.startsWith("#decision"));
  const today = new Date().toLocaleDateString(locale, { timeZone: "Asia/Shanghai", year: "numeric", month: "long", day: "numeric", weekday: "long" });
  const show = (id: string): void => { if (layout.hidden.includes(id)) toggle(id); };
  const inOrder = (column: Column): PanelSpec[] => layout.order.flatMap((id) => PANELS.filter((panel) => panel.id === id && panel.column === column));
  return (
    <div className="ops-dashboard">
      <header className="ops-title">
        <h1>{t("今日总览")}</h1><span>{today}</span>
        <button type="button" className="atlas-action" aria-expanded={arranging} aria-controls="arrange-panels" onClick={() => setArranging(!arranging)}><SlidersHorizontal size={15} aria-hidden="true" />{t("排列面板")}</button>
      </header>
      {arranging ? (
        <section id="arrange-panels" className="atlas-surface ops-arrange" aria-label={t("排列面板")}>
          {COLUMNS.map(([column, title]) => (
            <fieldset key={column}>
              <legend>{title}</legend>
              {inOrder(column).map((panel, index, all) => (
                <div key={panel.id}>
                  <label><input type="checkbox" checked={!layout.hidden.includes(panel.id)} onChange={() => toggle(panel.id)} />{panel.title}</label>
                  <button type="button" className="vnext-icon-button" disabled={index === 0} aria-label={t("{0}上移", panel.title)} onClick={() => move(panel.id, -1)}><ArrowUp size={14} /></button>
                  <button type="button" className="vnext-icon-button" disabled={index === all.length - 1} aria-label={t("{0}下移", panel.title)} onClick={() => move(panel.id, 1)}><ArrowDown size={14} /></button>
                </div>
              ))}
            </fieldset>
          ))}
          <button type="button" className="atlas-action" onClick={reset}>{t("恢复默认")}</button>
        </section>
      ) : null}
      <PipelineHealthPanel view={operations} show={show} />
      <HybridLine />
      <KpiRow operations={operations} show={show} />
      <div className="ops-columns">
        {COLUMNS.map(([column]) => (
          <div key={column} className="atlas-stack">
            {inOrder(column).filter(shown).map((panel) => <div key={panel.id} className="ops-slot">{panel.show(operations)}</div>)}
          </div>
        ))}
      </div>
    </div>
  );
}
