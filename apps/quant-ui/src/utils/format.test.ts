import { describe, expect, it } from "vitest";
import { formatNumber, formatPercent } from "./format";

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
});
