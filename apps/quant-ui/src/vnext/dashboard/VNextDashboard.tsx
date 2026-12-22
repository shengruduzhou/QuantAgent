import { useOperationsHealth } from "../../hooks/useOperationsHealth";
import { DatasetFreshness, Deadlines } from "./DataTimeliness";
import { JobsBrief } from "./JobsBrief";
import { PaperAccountStrip } from "./PaperAccountStrip";
import { PipelineHealthPanel } from "./PipelineHealthPanel";
import { ResearchState } from "./ResearchState";

/** The morning page: what is broken, what is true today, what to do next. */
export function VNextDashboard(): JSX.Element {
  const operations = useOperationsHealth();
  const today = new Date().toLocaleDateString("zh-CN", { timeZone: "Asia/Shanghai", year: "numeric", month: "long", day: "numeric", weekday: "long" });
  return (
    <div className="ops-dashboard">
      <header className="ops-title"><h1>今日总览</h1><span>{today}</span></header>
      <PipelineHealthPanel view={operations} />
      {operations.health ? (
        <div className="ops-columns">
          <DatasetFreshness datasets={operations.health.datasets} />
          <Deadlines deadlines={operations.health.deadlines} />
        </div>
      ) : null}
      <div className="ops-columns even">
        <ResearchState />
        <div className="atlas-stack"><PaperAccountStrip /><JobsBrief /></div>
      </div>
    </div>
  );
}
