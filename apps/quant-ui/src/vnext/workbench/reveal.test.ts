import { expect, test, vi } from "vitest";
import { reveal } from "./reveal";

const at = (left: number, top: number, width: number, height: number): HTMLElement => {
  const element = document.createElement("div");
  vi.spyOn(element, "getBoundingClientRect").mockReturnValue({ left, top, width, height, right: left + width, bottom: top + height } as DOMRect);
  return element;
};

test.each([
  ["in sight", at(0, 100, 400, 40), [0, 0]],
  ["below the list", at(0, 900, 400, 40), [0, 770]], // to the middle: 900 - (300 - 40) / 2
  ["wider than the list, as the row of a wide table", at(0, 900, 1120, 40), [0, 770]],
  ["to the right of it", at(700, 0, 200, 40), [600, 0]],
])("an item %s", (_where, item, [left, top]) => {
  const list = at(0, 0, 400, 300);
  reveal(list, item);
  expect([list.scrollLeft, list.scrollTop]).toEqual([left, top]);
});
