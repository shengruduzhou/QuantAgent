import { describe, expect, test } from "vitest";
import type { KlineBar } from "../../api/types";
import { buildMarketAnalytics, maxDrawdown, sessionReturn } from "./marketAnalytics";

function bars(closes: number[]): KlineBar[] {
  return closes.map((close, index) => ({
    datetime: new Date(Date.UTC(2025, 0, index + 1)).toISOString(),
    symbol: "600519.SH",
    open: close,
    high: close + 1,
    low: close - 1,
    close,
    volume: 1_000_000,
    amount: 100_000_000 + index,
  }));
}

describe("market analytics", () => {
  test("uses full-session anchors instead of partial lookbacks", () => {
    const values = bars(Array.from({ length: 121 }, (_, index) => 100 + index));
    expect(sessionReturn(values, 20)).toBeCloseTo(220 / 200 - 1, 8);
    expect(sessionReturn(values.slice(-20), 20)).toBeNull();
  });

  test("measures drawdown from the window's own peak", () => {
    expect(maxDrawdown(bars([10, 12, 11, 9, 8]), 5)).toBeCloseTo(8 / 12 - 1, 8);
  });

  test("a window the history does not cover is unmeasured, not zero", () => {
    const analytics = buildMarketAnalytics(bars(Array.from({ length: 70 }, (_, index) => 100 + index)));
    expect(analytics.return60).toBeCloseTo(169 / 109 - 1, 8);
    expect(analytics.return120).toBeNull();
    expect(analytics.averageAmount20).toBeCloseTo(100_000_000 + 59.5, 6);
  });
});
