export type WorkspaceDensity = "compact" | "comfortable";
export type WorkspaceTheme = "night" | "dawn" | "day";
export type WorkspaceDockTab = "tasks" | "logs" | "alerts" | "resources";
export type WorkspaceSplitDirection = "right" | "bottom";

export interface WorkspaceTab {
  id: string;
  moduleId: string;
  path: string;
  title: string;
  pinned: boolean;
  /** Made by "copy instance": the one way to have a page in two tabs. */
  copy?: boolean;
  createdAt: number;
}

export interface WorkspaceSplit {
  direction: WorkspaceSplitDirection;
  tabId: string;
}

export interface SavedWorkspaceState {
  version: 3;
  railExpanded: boolean;
  dockOpen: boolean;
  dockTab: WorkspaceDockTab;
  dockSize: number;
  density: WorkspaceDensity;
  theme: WorkspaceTheme;
  tabs: WorkspaceTab[];
  activeTabId: string;
  closedTabs: WorkspaceTab[];
  split: WorkspaceSplit | null;
}
