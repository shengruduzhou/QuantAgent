import { newId } from "../../utils/id";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { currentPath, moduleForVNextPath } from "./modules";
import type {
  SavedWorkspaceState,
  WorkspaceDensity,
  WorkspaceDockTab,
  WorkspaceSplitDirection,
  WorkspaceTab,
  WorkspaceTheme,
} from "./types";

const STORAGE_KEY = "quantagent.workstation.vnext.v2";
const MAX_TABS = 16;
const MAX_CLOSED_TABS = 12;
/** Tells the address of a copied tab from that of the first one. */
const COPY = "workspaceInstance";

export function canonicalPath(path: string): string {
  const url = new URL(currentPath(path), window.location.origin);
  url.searchParams.delete("ui");
  const search = url.searchParams.toString();
  return `${url.pathname}${search ? `?${search}` : ""}`;
}

function createTab(path: string, pinned = false): WorkspaceTab {
  const normalizedPath = canonicalPath(path);
  const module = moduleForVNextPath(normalizedPath);
  return {
    id: newId("workspace"),
    moduleId: module.id,
    path: normalizedPath,
    title: module.label,
    pinned,
    createdAt: Date.now(),
  };
}

function defaultState(path: string): SavedWorkspaceState {
  const tab = createTab(path, path === "/");
  return {
    version: 3,
    railExpanded: window.innerWidth > 1_400,
    dockOpen: false,
    dockTab: "tasks",
    dockSize: 230,
    density: "comfortable",
    theme: "night",
    tabs: [tab],
    activeTabId: tab.id,
    closedTabs: [],
    split: null,
  };
}

function isTab(value: unknown): value is WorkspaceTab {
  if (!value || typeof value !== "object") return false;
  const tab = value as Partial<WorkspaceTab>;
  return typeof tab.id === "string" && typeof tab.path === "string" && typeof tab.moduleId === "string";
}

/** A pinned tab keeps its address: another one of its page opens beside it. The start page, pinned from the beginning, has one tab. */
const keeps = (tab: WorkspaceTab): boolean => tab.pinned && tab.moduleId !== moduleForVNextPath("/").id;

/** One tab for a page, with the page's last address. Copies and pinned tabs stay; the one in the second pane stays and counts for neither. */
function onePerPage(tabs: WorkspaceTab[], activeTabId: string, splitTabId: string | undefined): WorkspaceTab[] {
  return tabs.filter((tab, index) => tab.id === activeTabId || tab.id === splitTabId || tab.copy || tab.pinned
    || !tabs.some((other, at) => other.moduleId === tab.moduleId && other.id !== splitTabId && !other.copy && !keeps(other) && (at > index || other.id === activeTabId)));
}

function normalizeTab(tab: WorkspaceTab): WorkspaceTab {
  const path = canonicalPath(tab.path);
  const module = moduleForVNextPath(path);
  return {
    id: tab.id,
    path,
    moduleId: module.id,
    title: module.label,
    pinned: Boolean(tab.pinned),
    copy: Boolean(tab.copy) || path.includes(`${COPY}=`),
    createdAt: Number(tab.createdAt) || Date.now(),
  };
}

/** The oldest tabs go first; pinned ones and those a pane shows stay. */
function limitTabs(tabs: WorkspaceTab[], ...onScreen: Array<string | undefined>): WorkspaceTab[] {
  if (tabs.length <= MAX_TABS) return tabs;
  const held = (tab: WorkspaceTab): boolean => tab.pinned || onScreen.includes(tab.id);
  const kept = tabs.filter(held).slice(0, MAX_TABS);
  const available = Math.max(1, MAX_TABS - kept.length);
  const recent = tabs.filter((tab) => !held(tab)).slice(-available);
  const retained = new Set([...kept, ...recent].map((tab) => tab.id));
  return tabs.filter((tab) => retained.has(tab.id));
}

function loadState(path: string): SavedWorkspaceState {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return defaultState(path);
    const parsed = JSON.parse(raw) as Partial<SavedWorkspaceState>;
    const saved = Array.isArray(parsed.tabs) ? parsed.tabs.filter(isTab).map(normalizeTab) : [];
    if (!saved.length) return defaultState(path);
    const activeTabId = saved.some((tab) => tab.id === parsed.activeTabId) ? parsed.activeTabId as string : saved[0].id;
    const tabs = limitTabs(onePerPage(saved, activeTabId, parsed.split?.tabId));
    return {
      version: 3,
      railExpanded: parsed.railExpanded !== false,
      dockOpen: Boolean(parsed.dockOpen),
      dockTab: ["tasks", "logs", "alerts", "resources"].includes(String(parsed.dockTab))
        ? parsed.dockTab as WorkspaceDockTab
        : "tasks",
      dockSize: Math.min(420, Math.max(160, Number(parsed.dockSize) || 230)),
      density: parsed.density === "compact" ? "compact" : "comfortable",
      theme: ["night", "dawn", "day"].includes(String(parsed.theme)) ? parsed.theme as WorkspaceTheme : "night",
      tabs,
      activeTabId,
      closedTabs: Array.isArray(parsed.closedTabs) ? parsed.closedTabs.filter(isTab).map(normalizeTab).slice(0, MAX_CLOSED_TABS) : [],
      split: parsed.split
        && tabs.some((tab) => tab.id === parsed.split?.tabId)
        && ["right", "bottom"].includes(String(parsed.split.direction))
        ? { tabId: parsed.split.tabId, direction: parsed.split.direction as WorkspaceSplitDirection }
        : null,
    };
  } catch {
    return defaultState(path);
  }
}

function withInstance(path: string): string {
  const url = new URL(canonicalPath(path), window.location.origin);
  url.searchParams.set(COPY, newId("workspace"));
  return `${url.pathname}${url.search}`;
}

export function useWorkspaceStore() {
  const location = useLocation();
  const navigate = useNavigate();
  const routePath = canonicalPath(`${location.pathname}${location.search}`);
  const [state, setState] = useState<SavedWorkspaceState>(() => loadState(routePath));

  useEffect(() => {
    setState((current) => {
      // The main pane never takes the second pane's tab for itself: it shows it only where the reader has pressed that tab.
      const own = current.tabs.filter((tab) => tab.id !== current.split?.tabId);
      const reading = current.tabs.find((tab) => tab.id === current.activeTabId);
      const existing = reading?.path === routePath ? reading : own.find((tab) => tab.path === routePath);
      if (existing) return existing.id === current.activeTabId ? current : { ...current, activeTabId: existing.id };
      // Another address of a page that is open: the tab being read, or else the one this page has.
      const page = moduleForVNextPath(routePath).id;
      const free = own.filter((tab) => tab.moduleId === page && !keeps(tab));
      const open = free.find((tab) => tab.id === current.activeTabId) ?? free.find((tab) => !tab.copy);
      if (open) return { ...current, activeTabId: open.id, tabs: current.tabs.map((tab) => tab.id === open.id ? { ...tab, path: routePath } : tab) };
      const tab = createTab(routePath, routePath === "/" && !current.tabs.some((other) => other.pinned && other.moduleId === page));
      return { ...current, tabs: limitTabs([...current.tabs, tab], current.split?.tabId), activeTabId: tab.id };
    });
  }, [routePath]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
      // The workspace remains usable without persistence.
    }
  }, [state]);

  const activeTab = useMemo(
    () => state.tabs.find((tab) => tab.id === state.activeTabId) ?? state.tabs[0],
    [state.activeTabId, state.tabs],
  );
  const splitTab = useMemo(
    () => state.split ? state.tabs.find((tab) => tab.id === state.split?.tabId) ?? null : null,
    [state.split, state.tabs],
  );

  const activateTab = useCallback((tabId: string) => {
    const tab = state.tabs.find((item) => item.id === tabId);
    if (!tab) return;
    setState((current) => ({ ...current, activeTabId: tabId }));
    navigate(tab.path);
  }, [navigate, state.tabs]);

  /** Which tab shows it follows from the address, as for a link inside a page; only a copy opens one of its own. */
  const openPath = useCallback((path: string, newInstance = false) => {
    if (!newInstance) {
      navigate(path);
      return;
    }
    const tab = { ...createTab(withInstance(path)), copy: true };
    setState((current) => ({ ...current, tabs: limitTabs([...current.tabs, tab]), activeTabId: tab.id }));
    navigate(tab.path);
  }, [navigate]);

  /** What a page in the second pane does with its address. It moves that pane only, and a pinned tab keeps its address:
   *  where the tab shown cannot change (pinned, also in the main pane, or another page), the pane goes to another one. */
  const openInSplit = useCallback((path: string) => {
    setState((current) => {
      const shown = current.tabs.find((tab) => tab.id === current.split?.tabId);
      if (!current.split || !shown) return current;
      const next = canonicalPath(path);
      if (next === shown.path) return current;
      const page = moduleForVNextPath(next).id;
      const free = current.tabs.filter((tab) => tab.id !== current.activeTabId);
      const open = (shown.moduleId === page && !keeps(shown) ? free.find((tab) => tab.id === shown.id) : undefined)
        ?? free.find((tab) => tab.path === next)
        ?? free.find((tab) => tab.moduleId === page && !tab.copy && !keeps(tab));
      const tab = open ? { ...open, path: next } : createTab(next);
      const tabs = open ? current.tabs.map((other) => other.id === tab.id ? tab : other) : limitTabs([...current.tabs, tab], current.activeTabId, tab.id);
      return { ...current, tabs, split: { ...current.split, tabId: tab.id } };
    });
  }, []);

  /** A page from the side bar: its tab as it was left. The second pane keeps its own here too. */
  const openPage = useCallback((path: string) => {
    const tabs = state.tabs.filter((tab) => tab.moduleId === moduleForVNextPath(path).id && (tab.id === state.activeTabId || tab.id !== state.split?.tabId));
    const open = tabs.find((tab) => tab.id === state.activeTabId) ?? tabs.find((tab) => !tab.copy && !keeps(tab)) ?? tabs[0];
    if (open) activateTab(open.id);
    else navigate(path);
  }, [activateTab, navigate, state.activeTabId, state.split, state.tabs]);

  const closeTab = useCallback((tabId: string) => {
    setState((current) => {
      const target = current.tabs.find((tab) => tab.id === tabId);
      if (!target || target.pinned) return current;
      let tabs = current.tabs.filter((tab) => tab.id !== tabId);
      const split = current.split?.tabId === tabId ? null : current.split;
      let activeTabId = current.activeTabId;
      if (activeTabId === tabId || !tabs.length) {
        // The tab before it, else the first one left: never the second pane's, which nobody pressed.
        const own = tabs.filter((tab) => tab.id !== split?.tabId);
        const before = own.filter((tab) => current.tabs.indexOf(tab) < current.tabs.indexOf(target));
        let fallback = before[before.length - 1] ?? own[0];
        if (!fallback) {
          fallback = createTab("/", !tabs.some((tab) => tab.pinned && tab.moduleId === moduleForVNextPath("/").id));
          tabs = [...tabs, fallback];
        }
        activeTabId = fallback.id;
        window.setTimeout(() => navigate(fallback.path), 0);
      }
      return {
        ...current,
        tabs,
        activeTabId,
        closedTabs: [target, ...current.closedTabs].slice(0, MAX_CLOSED_TABS),
        split,
      };
    });
  }, [navigate]);

  const togglePin = useCallback((tabId: string) => {
    setState((current) => ({
      ...current,
      tabs: current.tabs.map((tab) => tab.id === tabId ? { ...tab, pinned: !tab.pinned } : tab),
    }));
  }, []);

  const duplicateTab = useCallback((tabId: string) => {
    const source = state.tabs.find((tab) => tab.id === tabId);
    if (source) openPath(source.path, true);
  }, [openPath, state.tabs]);

  const closeOtherTabs = useCallback((tabId: string) => {
    setState((current) => {
      const keep = current.tabs.filter((tab) => tab.id === tabId || tab.pinned);
      const removed = current.tabs.filter((tab) => !keep.includes(tab));
      const target = keep.find((tab) => tab.id === tabId) ?? keep[0];
      window.setTimeout(() => navigate(target.path), 0);
      return {
        ...current,
        tabs: keep,
        activeTabId: target.id,
        closedTabs: [...removed.reverse(), ...current.closedTabs].slice(0, MAX_CLOSED_TABS),
        split: current.split && keep.some((tab) => tab.id === current.split?.tabId) ? current.split : null,
      };
    });
  }, [navigate]);

  const reorderTabs = useCallback((sourceId: string, targetId: string) => {
    if (sourceId === targetId) return;
    setState((current) => {
      const sourceIndex = current.tabs.findIndex((tab) => tab.id === sourceId);
      const targetIndex = current.tabs.findIndex((tab) => tab.id === targetId);
      if (sourceIndex < 0 || targetIndex < 0) return current;
      const tabs = [...current.tabs];
      const [source] = tabs.splice(sourceIndex, 1);
      tabs.splice(targetIndex, 0, source);
      return { ...current, tabs };
    });
  }, []);

  const reopenLastTab = useCallback(() => {
    setState((current) => {
      const [closed, ...rest] = current.closedTabs;
      if (!closed) return current;
      window.setTimeout(() => navigate(closed.path), 0);
      if (!closed.copy) return { ...current, closedTabs: rest }; // the page may have been opened again since
      const tab = { ...closed, id: newId("workspace"), pinned: false };
      return { ...current, tabs: limitTabs([...current.tabs, tab]), activeTabId: tab.id, closedTabs: rest };
    });
  }, [navigate]);

  const setSplit = useCallback((tabId: string, direction: WorkspaceSplitDirection) => {
    setState((current) => ({ ...current, split: { tabId, direction } }));
  }, []);

  const resetWorkspace = useCallback(() => {
    const reset = defaultState("/");
    setState(reset);
    navigate("/");
  }, [navigate]);

  return {
    state,
    activeTab,
    splitTab,
    activateTab,
    openPath,
    openPage,
    openInSplit,
    closeTab,
    togglePin,
    duplicateTab,
    closeOtherTabs,
    reorderTabs,
    reopenLastTab,
    setSplit,
    clearSplit: () => setState((current) => ({ ...current, split: null })),
    toggleRail: () => setState((current) => ({ ...current, railExpanded: !current.railExpanded })),
    toggleDock: () => setState((current) => ({ ...current, dockOpen: !current.dockOpen })),
    setDockTab: (dockTab: WorkspaceDockTab) => setState((current) => ({ ...current, dockTab, dockOpen: true })),
    setDockSize: (dockSize: number) => setState((current) => ({ ...current, dockSize: Math.min(420, Math.max(160, dockSize)) })),
    setDensity: (density: WorkspaceDensity) => setState((current) => ({ ...current, density })),
    setTheme: (theme: WorkspaceTheme) => setState((current) => ({ ...current, theme })),
    resetWorkspace,
  };
}
