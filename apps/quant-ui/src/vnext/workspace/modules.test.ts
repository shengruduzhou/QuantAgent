import { describe, expect, test } from "vitest";
import { currentPath, moduleForVNextPath, vnextModules } from "./modules";

describe("VNext module routing", () => {
  test("each destination has exactly one navigation entry", () => {
    const paths = vnextModules.map((module) => module.path);
    expect(new Set(paths).size).toBe(paths.length);
    expect(paths.every((path) => !path.includes("?"))).toBe(true);
  });

  test("views and entity context stay inside the owning module", () => {
    expect(moduleForVNextPath("/runtime?view=data").id).toBe("runtime");
    expect(moduleForVNextPath("/settings?view=jobs").id).toBe("settings");
    expect(moduleForVNextPath("/models?modelId=model-v12-4").id).toBe("model");
    expect(moduleForVNextPath("/backtests?run=backtest-vnext").id).toBe("backtest");
  });

  test("a retired page leads to the registered page that took over", () => {
    for (const retired of ["/fuyao-research", "/market-playbooks?id=13", "/fund-research", "/selection", "/reports", "/parity"]) {
      const target = currentPath(retired);
      expect(target).not.toBe(retired);
      expect(vnextModules.some((module) => module.path === new URL(target, window.location.origin).pathname)).toBe(true);
    }
    expect(currentPath("/models?modelId=m1")).toBe("/models?modelId=m1");
  });
});
