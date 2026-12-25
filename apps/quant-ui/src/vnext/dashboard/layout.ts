import { useState } from "react";

export type Column = "main" | "side";
export interface PanelPlace { id: string; column: Column }
export interface Layout { order: string[]; hidden: string[] }

const KEY = "quantagent.dashboard.v1";

/** The stored arrangement, repaired: unknown panels go, panels added since then come at their usual place. */
export function readLayout(panels: PanelPlace[], stored: string | null): Layout {
  const ids = panels.map((panel) => panel.id);
  let saved: Partial<Layout> = {};
  try {
    saved = JSON.parse(stored ?? "{}") as Partial<Layout>;
  } catch {
    // an unreadable arrangement is no reason to show no page
  }
  const texts = (value: unknown): string[] => (Array.isArray(value) ? value.filter((id): id is string => ids.includes(id as string)) : []);
  const order = [...new Set(texts(saved?.order))];
  ids.forEach((id, index) => { if (!order.includes(id)) order.splice(order.indexOf(ids[index - 1]) + 1, 0, id); });
  return { order, hidden: texts(saved?.hidden) };
}

/** Swaps a panel with its neighbour in the same column. */
export function moved(layout: Layout, panels: PanelPlace[], id: string, step: -1 | 1): Layout {
  const column = panels.find((panel) => panel.id === id)?.column;
  const peers = layout.order.filter((other) => panels.find((panel) => panel.id === other)?.column === column);
  const other = peers[peers.indexOf(id) + step];
  if (!other) return layout;
  return { ...layout, order: layout.order.map((item) => (item === id ? other : item === other ? id : item)) };
}

export function useLayout(panels: PanelPlace[]): { layout: Layout; toggle: (id: string) => void; move: (id: string, step: -1 | 1) => void; reset: () => void } {
  const [layout, setLayout] = useState(() => readLayout(panels, localStorage.getItem(KEY)));
  const keep = (next: Layout): void => { localStorage.setItem(KEY, JSON.stringify(next)); setLayout(next); };
  return {
    layout,
    toggle: (id) => keep({ ...layout, hidden: layout.hidden.includes(id) ? layout.hidden.filter((other) => other !== id) : [...layout.hidden, id] }),
    move: (id, step) => keep(moved(layout, panels, id, step)),
    reset: () => { localStorage.removeItem(KEY); setLayout(readLayout(panels, null)); },
  };
}
