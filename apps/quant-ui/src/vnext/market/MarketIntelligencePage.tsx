import { useSearchParams } from "react-router-dom";
import { SegmentedTabs, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { FinancialView } from "./FinancialView";
import { FundView } from "./FundView";
import { PulseView } from "./PulseView";
import { SectorView } from "./SectorView";

const VIEWS = [
  { id: "pulse", label: "市场脉冲" },
  { id: "sector", label: "行业与概念" },
  { id: "financial", label: "财务" },
  { id: "funds", label: "基金" },
] as const;
type View = (typeof VIEWS)[number]["id"];

export function MarketIntelligencePage(): JSX.Element {
  const [params, setParams] = useSearchParams();
  const view = VIEWS.find((item) => item.id === params.get("view"))?.id ?? "pulse";
  const open = (next: View): void => {
    const updated = new URLSearchParams(params);
    updated.set("view", next);
    setParams(updated);
  };
  return (
    <div className="page institutional-workbench market-page">
      <WorkbenchHeader eyebrow="同花顺 Fuyao" title="市场情报" description="当日市场观察，只供研究，不构成交易指令。" />
      <SegmentedTabs label="市场视图" items={[...VIEWS]} active={view} onChange={open} />
      {view === "pulse" ? <PulseView /> : view === "sector" ? <SectorView /> : view === "financial" ? <FinancialView initialSymbol={params.get("symbol")?.toUpperCase() ?? "600519.SH"} /> : <FundView />}
    </div>
  );
}
