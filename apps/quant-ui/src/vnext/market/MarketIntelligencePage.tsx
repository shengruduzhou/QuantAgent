import { useSearchParams } from "react-router-dom";
import { SegmentedTabs, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { MarketToday } from "../dashboard/MarketToday";
import { FinancialView } from "./FinancialView";
import { FundView } from "./FundView";
import { PulseView } from "./PulseView";
import { SectorView } from "./SectorView";
import { t } from "../../i18n";

const VIEWS = [
  { id: "pulse", label: t("市场脉冲") },
  { id: "sector", label: t("行业与概念") },
  { id: "financial", label: t("财务") },
  { id: "funds", label: t("基金") },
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
      <WorkbenchHeader title={t("市场情报")} description={t("本机的日行情。连接同花顺之后，还有当日的榜单、板块、财务和基金。只供研究，不构成交易指令。")} />
      <SegmentedTabs label={t("市场视图")} items={[...VIEWS]} active={view} onChange={open} />
      {view === "pulse" ? <><MarketToday /><PulseView /></> : view === "sector" ? <SectorView /> : view === "financial" ? <FinancialView initialSymbol={params.get("symbol")?.toUpperCase() ?? "600519.SH"} /> : <FundView />}
    </div>
  );
}
