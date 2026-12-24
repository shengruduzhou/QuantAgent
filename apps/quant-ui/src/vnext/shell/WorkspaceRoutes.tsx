import { lazy, Suspense } from "react";
import { Route, Routes } from "react-router-dom";
import { ErrorBoundary } from "../../components/ErrorBoundary";
import { StateView } from "../../components/StateView";
import { WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { t } from "../../i18n";

const VNextDashboard = lazy(() => import("../dashboard/VNextDashboard").then((module) => ({ default: module.VNextDashboard })));
const StrategyStudio = lazy(() => import("../strategy/StrategyPage").then((module) => ({ default: module.StrategyPage })));
const ResearchRuns = lazy(() => import("../runs/ResearchRunsPage").then((module) => ({ default: module.ResearchRunsPage })));
const DecisionCouncil = lazy(() => import("../council/DecisionCouncilPage").then((module) => ({ default: module.DecisionCouncilPage })));
const Fusion = lazy(() => import("../fusion/FusionPage").then((module) => ({ default: module.FusionPage })));
const Stock = lazy(() => import("../market/StockPage").then((module) => ({ default: module.StockPage })));
const MarketIntelligence = lazy(() => import("../market/MarketIntelligencePage").then((module) => ({ default: module.MarketIntelligencePage })));
const Backtests = lazy(() => import("../../pages/BacktestLabPage").then((module) => ({ default: module.BacktestLabPage })));
const PaperAccount = lazy(() => import("../paper/PaperAccountPage").then((module) => ({ default: module.PaperAccountPage })));
const Factors = lazy(() => import("../../pages/FactorCenterPage").then((module) => ({ default: module.FactorCenterPage })));
const Models = lazy(() => import("../research/ModelsPage").then((module) => ({ default: module.ModelsPage })));
const Runtime = lazy(() => import("../data/DataPage").then((module) => ({ default: module.DataPage })));
const Governance = lazy(() => import("../governance/GovernancePage").then((module) => ({ default: module.GovernancePage })));
const Settings = lazy(() => import("../../pages/SettingsPage").then((module) => ({ default: module.SettingsPage })));
const Help = lazy(() => import("../../pages/HelpCenterPage").then((module) => ({ default: module.HelpCenterPage })));

export function WorkspaceRoutes({ location }: { location: string }): JSX.Element {
  return (
    <ErrorBoundary scope="workspace" resetKey={location} location={location}>
    <Suspense fallback={<StateView state="loading" title={t("正在打开页面")} />}>
      <Routes location={location}>
        <Route path="/" element={<VNextDashboard />} />
        <Route path="/strategy" element={<StrategyStudio />} />
        <Route path="/runs" element={<ResearchRuns />} />
        <Route path="/fusion" element={<Fusion />} />
        <Route path="/council" element={<DecisionCouncil />} />
        <Route path="/market-intelligence" element={<MarketIntelligence />} />
        <Route path="/stock-replay" element={<Stock />} />
        <Route path="/backtests" element={<Backtests />} />
        <Route path="/paper" element={<PaperAccount />} />
        <Route path="/factors" element={<Factors />} />
        <Route path="/models" element={<Models />} />
        <Route path="/runtime" element={<Runtime />} />
        <Route path="/governance" element={<Governance />} />
        <Route path="/settings" element={<Settings />} />
        <Route path="/help" element={<Help />} />
        <Route path="*" element={<div className="page institutional-workbench"><WorkbenchHeader eyebrow="QuantAgent" title={t("没有这个页面")} description={t("从左侧选一个页面，或者用上方的搜索。")} /></div>} />
      </Routes>
    </Suspense>
    </ErrorBoundary>
  );
}
