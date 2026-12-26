import { describe, expect, it } from "vitest";
import { beijingTime, chinaTime, formatAmount, formatNumber, formatPercent, signed, withWeekday } from "./format";

const PAGES = import.meta.glob<string>("../**/*.tsx", { query: "?raw", import: "default", eager: true });

describe("a time is read on the exchange's clock, and the page says so", () => {
  it("converts a time from any clock and names the clock it shows", () => {
    expect(chinaTime("2026-12-26T00:31:00+09:00")).toBe("2026-12-25 23:31");
    expect(beijingTime(Date.parse("2026-12-25T15:31:00Z"))).toBe("2026-12-25 23:31（北京时间）");
    expect([beijingTime(null), beijingTime("soon")]).toEqual([null, null]);
  });

  it("puts the clock into the header of every column of times", () => {
    const headers = Object.values(PAGES).flatMap((page) => [...page.matchAll(/header: t\("([^"]+)"\)[^\n]*chinaTime\(/g)].map(([, header]) => header));
    expect(headers.length).toBeGreaterThan(6);
    expect(headers.filter((header) => !header.includes("北京时间"))).toEqual([]);
  });
});

it("names the day of the week of a day to come, whatever the clock of the computer", () => {
  expect(["2026-12-28", "2027-01-02"].map(withWeekday)).toEqual(["2026-12-28（周一）", "2027-01-02（周六）"]);
});

describe("missing measurements are never rendered as zero", () => {
  it("formats absent numbers as 暂无, not 0", () => {
    expect(formatNumber(null)).toBe("暂无");
    expect(formatNumber(undefined)).toBe("暂无");
    expect(formatNumber(Number.NaN)).toBe("暂无");
    expect(formatPercent(null)).toBe("暂无");
    expect(formatPercent(undefined)).toBe("暂无");
    // A real zero is a measurement and must still print.
    expect(formatPercent(0)).toBe("0.00%");
  });

  it("writes one minus sign everywhere, and none on a figure that rounds to nothing", () => {
    expect([formatNumber(-6.9), formatPercent(-0.3525), formatAmount(-1.5e8), signed(-6.9)]).toEqual(["−6.90", "−35.25%", "−1.50亿", "−6.90"]);
    expect([signed(2.26), signed(10, 0), signed(0), signed(-0.001)]).toEqual(["+2.26", "+10", "0.00", "0.00"]);
    expect([formatNumber(-0.003), formatPercent(-0.00001), formatNumber(-0.05, 1)]).toEqual(["0.00", "0.00%", "−0.1"]);
  });
});
