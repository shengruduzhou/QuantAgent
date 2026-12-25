import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import type { WorkspaceTab } from "../workspace/types";
import { WorkspaceTabs } from "./WorkspaceTabs";

afterEach(cleanup);

const tab: WorkspaceTab = {
  id: "strategy",
  moduleId: "strategy",
  path: "/strategy",
  title: "策略实验室",
  pinned: false,
  createdAt: 1,
};

test("ellipsis exposes visible, actionable tab operations", () => {
  const duplicateTab = vi.fn();
  const closeTab = vi.fn();
  render(<WorkspaceTabs
    tabs={[tab]}
    activeTabId={tab.id}
    canReopen={false}
    activateTab={vi.fn()}
    closeTab={closeTab}
    togglePin={vi.fn()}
    duplicateTab={duplicateTab}
    closeOtherTabs={vi.fn()}
    reorderTabs={vi.fn()}
    reopenLastTab={vi.fn()}
    setSplit={vi.fn()}
    openLauncher={vi.fn()}
  />);

  const menuButton = screen.getByRole("button", { name: "管理 策略实验室 标签" });
  fireEvent.click(menuButton);
  expect(menuButton).toHaveAttribute("aria-expanded", "true");
  expect(screen.getByRole("menu", { name: "策略实验室 标签操作" })).toBeInTheDocument();

  fireEvent.click(screen.getByRole("menuitem", { name: "复制实例" }));
  expect(duplicateTab).toHaveBeenCalledWith("strategy");

  fireEvent.click(menuButton);
  fireEvent.click(screen.getByRole("menuitem", { name: "关闭标签" }));
  expect(closeTab).toHaveBeenCalledWith("strategy");
});

test("the tab menu works from the keyboard and gives focus back", () => {
  const props = {
    tabs: [tab], activeTabId: tab.id, canReopen: false, activateTab: vi.fn(), closeTab: vi.fn(), togglePin: vi.fn(),
    duplicateTab: vi.fn(), closeOtherTabs: vi.fn(), reorderTabs: vi.fn(), reopenLastTab: vi.fn(), setSplit: vi.fn(), openLauncher: vi.fn(),
  };
  render(<WorkspaceTabs {...props} />);
  const opener = screen.getByRole("button", { name: "管理 策略实验室 标签" });
  opener.focus();
  fireEvent.click(opener);
  const items = screen.getAllByRole("menuitem");
  expect(items[0]).toHaveFocus();
  fireEvent.keyDown(items[0], { key: "ArrowDown" });
  expect(items[1]).toHaveFocus();
  fireEvent.keyDown(items[1], { key: "ArrowUp" });
  fireEvent.keyDown(items[0], { key: "ArrowUp" });
  expect(items.at(-1)).toHaveFocus();

  fireEvent.keyDown(items[0], { key: "Escape" });
  expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  expect(opener).toHaveFocus();

  fireEvent.click(opener);
  fireEvent.pointerDown(document.body);
  expect(screen.queryByRole("menu")).not.toBeInTheDocument();
});

test("the strip moves to the active tab when that is out of sight, and nothing else moves", () => {
  // The strip shows 300 px; each tab is 200 px wide.
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function box(this: HTMLElement) {
    const [left, width] = this.classList.contains("vnext-tab-strip") ? [0, 300] : [[...this.parentElement!.children].indexOf(this) * 200, 200];
    return { left, right: left + width, width, top: 0, bottom: 38, height: 38 } as DOMRect;
  });
  const props = {
    tabs: [tab, { ...tab, id: "runs", path: "/runs", title: "研究运行" }], canReopen: false, activateTab: vi.fn(), closeTab: vi.fn(), togglePin: vi.fn(),
    duplicateTab: vi.fn(), closeOtherTabs: vi.fn(), reorderTabs: vi.fn(), reopenLastTab: vi.fn(), setSplit: vi.fn(), openLauncher: vi.fn(),
  };
  const view = render(<WorkspaceTabs {...props} activeTabId="strategy" />);
  const strip = view.container.querySelector(".vnext-tab-strip") as HTMLElement;
  expect(strip.scrollLeft).toBe(0);
  view.rerender(<WorkspaceTabs {...props} activeTabId="runs" />);
  expect(strip.scrollLeft).toBe(150);
  vi.restoreAllMocks();
});
