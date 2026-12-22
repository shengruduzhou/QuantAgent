import { describe, expect, it } from "vitest";
import css from "./styles/tokens.css?raw";
import { chartPalettes } from "./theme";

describe("chart palette", () => {
  // Canvas charts cannot read CSS variables, so the two copies must agree.
  it("matches the --viz tokens in every theme", () => {
    const blocks = [...css.matchAll(/--viz-1:[\s\S]*?--viz-8:[^;]+;/g)].map(([block]) => [...block.matchAll(/--viz-\d: (#[0-9a-f]{6});/g)].map(([, hex]) => hex));
    expect(blocks).toEqual([chartPalettes.night.series, chartPalettes.dawn.series, chartPalettes.day.series]);
  });
});
