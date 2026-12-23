import { describe, expect, it } from "vitest";
import css from "./styles/tokens.css?raw";
import { chartPalettes } from "./theme";

const sheets = import.meta.glob<string>("./styles/*.css", { query: "?raw", import: "default", eager: true });

describe("chart palette", () => {
  // Canvas charts cannot read CSS variables, so the two copies must agree.
  it("matches the --viz tokens in every theme", () => {
    const blocks = [...css.matchAll(/--viz-1:[\s\S]*?--viz-8:[^;]+;/g)].map(([block]) => [...block.matchAll(/--viz-\d: (#[0-9a-f]{6});/g)].map(([, hex]) => hex));
    expect(blocks).toEqual([chartPalettes.night.series, chartPalettes.dawn.series, chartPalettes.day.series]);
  });
});

describe("page layout", () => {
  // The module rail and the split view change the room a page has, so only the shell may ask how wide the window is.
  it("goes by the width of the pane", () => {
    const askingForTheWindow = Object.keys(sheets).filter((path) => /@media[^{]*width/.test(sheets[path]));
    expect(askingForTheWindow).toEqual(["./styles/shell.css"]);
    expect(sheets["./styles/shell.css"]).toMatch(/\.vnext-workspace-pane \{[^}]*container: pane \/ inline-size/);
  });
});
