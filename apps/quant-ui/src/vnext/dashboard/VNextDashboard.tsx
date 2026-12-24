import { useOperationsHealth } from "../../hooks/useOperationsHealth";
import { DatasetFreshness, Deadlines } from "./DataTimeliness";
import { BlindTestBrief, OpenDecisions } from "./OwnerPanels";
import { PipelineHealthPanel } from "./PipelineHealthPanel";
import { ResearchState } from "./ResearchState";
import { locale, t } from "../../i18n";

/** The morning page: what is broken, what is true today, what to do next. */
export function VNextDashboard(): JSX.Element {
  const operations = useOperationsHealth();
  const today = new Date().toLocaleDateString(locale, { timeZone: "Asia/Shanghai", year: "numeric", month: "long", day: "numeric", weekday: "long" });
  return (
    <div className="ops-dashboard">
      <header className="ops-title"><h1>{t("今日总览")}</h1><span>{today}</span></header>
      <PipelineHealthPanel view={operations} />
      <div className="ops-columns">
        <div className="atlas-stack">
          <OpenDecisions />
          {operations.health ? <DatasetFreshness datasets={operations.health.datasets} /> : null}
          <ResearchState />
        </div>
        <div className="atlas-stack">
          {operations.health ? <Deadlines deadlines={operations.health.deadlines} /> : null}
          <BlindTestBrief />
        </div>
      </div>
    </div>
  );
}
