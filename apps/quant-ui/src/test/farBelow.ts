import { vi } from "vitest";

const PANE = 700;
const DOWN = 2_000;

/** jsdom lays nothing out. This gives the pane a height, and puts the blocks with these ids `down` pixels below its top. */
export function farBelow(ids: string[], down = DOWN): void {
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const top = ids.includes(this.id) ? down - (this.closest(".pane, .vnext-workspace-pane")?.scrollTop ?? 0) : 0;
    return { top, bottom: top + PANE, height: PANE, left: 0, right: 0, width: 0 } as DOMRect;
  });
}
