import { afterEach, expect, test, vi } from "vitest";
import { panelFollows, priceSources } from "./prices";

const PRICES = { through: "2026-12-25", panel: "2026-12-24", snapshot: "2026-12-25", panelDueOn: "2026-12-28" };
const on = (now: string): unknown => vi.spyOn(Date, "now").mockReturnValue(Date.parse(now));
afterEach(() => vi.restoreAllMocks());

test("both sources of closing prices are named with their day, what reads them, and when the later one follows", () => {
  on("2026-12-26T04:00:00Z");
  expect(priceSources(PRICES)).toEqual([
    "收盘快照 2026-12-25：首页、个股图表、纸面账户估值",
    "日线主表 2026-12-24：因子和盲测打分；2026-12-28（周一）北京时间 12:00 前后（日本时间 13:00）更新",
  ]);
  expect(priceSources({ ...PRICES, snapshot: "2026-12-24", panelDueOn: null })[1]).toBe("日线主表 2026-12-24：因子和盲测打分"); // it has every session
});

test("an update that did not come is said, from the day after it was due", () => {
  on("2026-12-28T15:59:00Z"); // still Monday in Beijing
  expect(panelFollows(PRICES)).toContain("更新");
  expect(panelFollows(PRICES)).not.toContain("还没有");
  on("2026-12-28T16:00:00Z");
  expect(panelFollows(PRICES)).toBe("原定 2026-12-28（周一）更新，还没有");
});

test("a source that was never read is said to be unknown", () => {
  expect(priceSources({ through: null, panel: null, snapshot: null, panelDueOn: null })).toEqual(["还没有收盘快照", "日线主表（因子和盲测打分读它）到哪一天：未知"]);
});
