import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { WarningCircle, X } from "@phosphor-icons/react";
import type { JobSummary } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { useJobEvents } from "../../hooks/useJobEvents";
import { useOperationsHealth } from "../../hooks/useOperationsHealth";
import { usePaperAccount } from "../../hooks/usePaperAccount";
import { moduleForVNextPath } from "../workspace/modules";
import { useWorkspaceStore } from "../workspace/useWorkspaceStore";
import { EntityCommandPalette } from "./EntityCommandPalette";
import { GlobalCommandBar } from "./GlobalCommandBar";
import { ModuleRail } from "./ModuleRail";
import { useAnchor } from "./useAnchor";
import { useDialog } from "./useDialog";
import { OperationsDock } from "./OperationsDock";
import { WorkspaceRoutes } from "./WorkspaceRoutes";
import { WorkspaceTabs } from "./WorkspaceTabs";
import { VNextThemeContext } from "../theme";
import { t } from "../../i18n";

const PHONE = "(max-width: 760px)";

function subscribeToWidth(changed: () => void): () => void {
  window.addEventListener("resize", changed);
  return () => window.removeEventListener("resize", changed);
}

export function InstitutionalShell(): JSX.Element {
  const [commandOpen, setCommandOpen] = useState(false);
  const workspace = useWorkspaceStore();
  const operations = useOperationsHealth();
  const jobs = useApi<JobSummary[]>(["global-activity-jobs"], "/jobs", undefined, { refetchInterval: 5_000, staleTime: 2_000 });
  const paperAccount = usePaperAccount();
  const realtime = useJobEvents(true);
  const jobItems = jobs.data?.data ?? [];
  const phone = useSyncExternalStore(subscribeToWidth, () => window.matchMedia?.(PHONE).matches ?? false);
  const [drawer, setDrawer] = useState(false); // on a phone the module bar slides in over the page
  const railExpanded = phone ? drawer : workspace.state.railExpanded;
  const toggleRail = (): void => (phone ? setDrawer(!drawer) : workspace.toggleRail());
  const rail = useDialog<HTMLDivElement>(phone && drawer, () => setDrawer(false));
  const pane = useRef<HTMLElement>(null);
  useAnchor(pane);
  const activeModule = moduleForVNextPath(workspace.activeTab?.path ?? "/");
  const openCommand = useCallback(() => setCommandOpen(true), []);
  const pageName = workspace.activeTab?.title;

  useEffect(() => {
    document.title = pageName ? `${pageName} · QuantAgent` : "QuantAgent";
  }, [pageName]);

  useEffect(() => {
    const shortcut = (event: KeyboardEvent): void => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setCommandOpen(true);
      }
    };
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, []);

  if (!workspace.activeTab) return <div className="vnext-shell-fatal">{t("读不到工作区状态，请刷新页面。")}</div>;

  return (
    <VNextThemeContext.Provider value={workspace.state.theme}>
    <div
      className={`vnext-shell theme-${workspace.state.theme} rail-${railExpanded ? "expanded" : "collapsed"} density-${workspace.state.density}`}
      data-theme={workspace.state.theme}
      style={{ "--vnext-dock-height": workspace.state.dockOpen ? `${workspace.state.dockSize}px` : "32px" } as React.CSSProperties}
    >
      <button type="button" className="vnext-skip" onClick={() => document.getElementById("workspace")?.focus()}>{t("跳到正文")}</button>
      {phone && !drawer ? null : (
        <div className="vnext-rail-slot" ref={rail}>
          {phone ? <div className="vnext-rail-shade" role="presentation" onClick={() => setDrawer(false)} /> : null}
          <ModuleRail expanded={railExpanded} activeModuleId={activeModule.id} onToggle={toggleRail} openPath={(path) => { setDrawer(false); workspace.openPath(path); }} />
        </div>
      )}
      <GlobalCommandBar
        activeTab={workspace.activeTab}
        operations={operations}
        apiState={jobs.isError ? "error" : jobs.isPending ? "loading" : "ready"}
        paperAccount={paperAccount.data?.data?.riskState ? paperAccount.data.data : undefined}
        paperAccountState={paperAccount.isLoading ? "loading" : paperAccount.isError ? "error" : "ready"}
        jobs={jobItems}
        realtime={realtime}
        railExpanded={railExpanded}
        density={workspace.state.density}
        theme={workspace.state.theme}
        onToggleRail={toggleRail}
        onOpenCommand={openCommand}
        onOpenTasks={() => workspace.setDockTab("tasks")}
        setDensity={workspace.setDensity}
        setTheme={workspace.setTheme}
        openPath={workspace.openPath}
      />
      <WorkspaceTabs
        tabs={workspace.state.tabs}
        activeTabId={workspace.state.activeTabId}
        splitTabId={workspace.splitTab?.id}
        canReopen={Boolean(workspace.state.closedTabs.length)}
        activateTab={workspace.activateTab}
        closeTab={workspace.closeTab}
        togglePin={workspace.togglePin}
        duplicateTab={workspace.duplicateTab}
        closeOtherTabs={workspace.closeOtherTabs}
        reorderTabs={workspace.reorderTabs}
        reopenLastTab={workspace.reopenLastTab}
        setSplit={workspace.setSplit}
        openLauncher={openCommand}
      />
      <main className={`vnext-workspace ${workspace.state.split ? `split-${workspace.state.split.direction}` : "single"}`}>
        {jobs.isError ? (
          <div className="vnext-api-banner" role="alert"><WarningCircle size={16} /><span>{t("API 未连接，页面上的状态都是未知。先确认服务在运行（scripts/run_quant_ui.sh），再刷新。")}</span></div>
        ) : null}
        <section ref={pane} id="workspace" className="vnext-workspace-pane primary" tabIndex={0} aria-label={t("{0} 主工作区", workspace.activeTab.title)}>
          <WorkspaceRoutes location={workspace.activeTab.path} />
        </section>
        {workspace.splitTab && workspace.state.split ? (
          <section className="vnext-workspace-pane secondary" tabIndex={0} aria-label={t("{0} 分屏工作区", workspace.splitTab.title)}>
            <header className="vnext-split-header"><span>{workspace.splitTab.title}</span><code>{workspace.splitTab.path}</code><button type="button" onClick={workspace.clearSplit} aria-label={t("关闭分屏")}><X size={14} /></button></header>
            <WorkspaceRoutes location={workspace.splitTab.path} />
          </section>
        ) : null}
      </main>
      <OperationsDock
        open={workspace.state.dockOpen}
        tab={workspace.state.dockTab}
        size={workspace.state.dockSize}
        jobs={jobItems}
        operations={operations}
        setTab={workspace.setDockTab}
        toggle={workspace.toggleDock}
        setSize={workspace.setDockSize}
        openPath={workspace.openPath}
      />
      <EntityCommandPalette open={commandOpen} onClose={() => setCommandOpen(false)} openPath={workspace.openPath} />
    </div>
    </VNextThemeContext.Provider>
  );
}
