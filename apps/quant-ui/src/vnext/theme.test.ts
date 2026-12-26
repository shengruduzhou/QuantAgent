import { describe, expect, it, test } from "vitest";
import css from "./styles/tokens.css?raw";
import { chartPalettes } from "./theme";

const sheets = import.meta.glob<string>("./styles/*.css", { query: "?raw", import: "default", eager: true });
const declared = (selector: string): Record<string, string> =>
  Object.fromEntries([...css.slice(css.indexOf(`${selector} {`)).split("\n}")[0].matchAll(/--([\w-]+):\s*(#[0-9a-f]{6})/g)].map(([, name, hex]) => [name, hex]));
const night = declared(".vnext-shell");
const themes = { night, dawn: { ...night, ...declared(".vnext-shell.theme-dawn") }, day: { ...night, ...declared(".vnext-shell.theme-day") } };

const channels = (hex: string): number[] => [1, 3, 5].map((at) => parseInt(hex.slice(at, at + 2), 16));
const luminance = (hex: string): number => channels(hex).map((value) => value / 255).map((value) => (value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4))
  .reduce((sum, value, index) => sum + value * [0.2126, 0.7152, 0.0722][index], 0);
const contrast = (one: string, other: string): number => {
  const [light, dark] = [luminance(one), luminance(other)].sort((a, b) => b - a);
  return (light + 0.05) / (dark + 0.05);
};
/** What color-mix(in srgb, <over> 14%, <under>) gives: the ground of a chip. */
const tint = (over: string, under: string): string => `#${channels(over).map((value, index) => Math.round(value * 0.14 + channels(under)[index] * 0.86).toString(16).padStart(2, "0")).join("")}`;

const FORMULA = ["red", "green", "yellow", "cyan", "magenta", "blue", "orange", "purple"];

describe.each(Object.entries(themes))("the %s theme", (name, token) => {
  const faint = (inks: string[], grounds: string[], least: number): string[] =>
    inks.flatMap((ink) => grounds.filter((ground) => contrast(token[ink], token[ground]) < least).map((ground) => `${ink} on ${ground}`));
  const surfaces = ["canvas", "shell", "command", "surface-1", "surface-2", "surface-3", "surface-selected", "input", "elevated", "code"].map((surface) => `vnx-${surface}`);
  const states = ["primary", "agent", "realtime", "success", "warning", "danger"].map((state) => `vnx-${state}`);

  // A canvas cannot read CSS variables, so the two copies must agree.
  it("draws charts in the colours of the tokens", () => {
    expect(chartPalettes[name as keyof typeof themes]).toEqual({
      surface: token["vnx-surface-1"], ink: token["vnx-text"], text: token["vnx-text-soft"], muted: token["vnx-muted"], grid: token["vnx-line-soft"], axis: token["vnx-line-strong"],
      selected: token["vnx-surface-selected"], positive: token["market-up"], negative: token["market-down"], primary: token["vnx-primary"], danger: token["vnx-danger"],
      series: [token["viz-1"], token["viz-2"], token["viz-3"]],
      formula: Object.fromEntries(FORMULA.map((hue) => [hue, token[`formula-${hue}`]])),
    });
  });

  it("can be read: text 4.5:1 on every surface, also in a chip", () => {
    expect(faint(["vnx-text", "vnx-text-bright", "vnx-text-soft", "vnx-muted", "vnx-primary-strong", "market-up", "market-down", ...states], surfaces, 4.5)).toEqual([]);
    expect(states.filter((state) => contrast(token[state === "vnx-primary" ? "vnx-primary-strong" : state], tint(token[state], token["vnx-surface-1"])) < 4.5)).toEqual([]);
  });

  it("shows where to type and what is drawn: 3:1", () => {
    expect(faint(["vnx-line-field"], surfaces.filter((surface) => !/3|selected|code/.test(surface)), 3)).toEqual([]);
    expect(faint(["viz-1", "viz-2", "viz-3", ...FORMULA.map((hue) => `formula-${hue}`)], ["vnx-surface-1"], 3)).toEqual([]);
  });
});

test("no text is smaller than 12 px, and only the scale sets sizes", () => {
  const scale = [...css.matchAll(/--vnx-text-(?:micro|small|body|lead|title|display): (?:max\((\d+)px|calc\((\d+)px)/g)].map(([, least, size]) => Number(least ?? size) - (least ? 0 : 1));
  expect(scale).toHaveLength(6);
  expect(Math.min(...scale)).toBe(12); // compact takes one pixel off the calc() ones
  expect(Object.keys(sheets).filter((path) => /font(-size)?:[^;]*?\s\d+px/.test(sheets[path]))).toEqual([]);
});

describe("page layout", () => {
  // The module rail and the split view change the room a page has, so only the shell may ask how wide the window is.
  // The type scale does too: it goes by the screen, not by the pane.
  it("goes by the width of the pane", () => {
    const askingForTheWindow = Object.keys(sheets).filter((path) => /@media[^{]*width/.test(sheets[path]));
    expect(askingForTheWindow).toEqual(["./styles/shell.css", "./styles/tokens.css"]);
    expect(sheets["./styles/shell.css"]).toMatch(/\.vnext-workspace-pane \{[^}]*container: pane \/ inline-size/);
  });

  it("wraps a bar of filters: what is cut off at the edge of a phone nobody finds", () => {
    const [bar] = sheets["./styles/workbench.css"].match(/\.iw-segmented-tabs \{[^}]*\}/) ?? [];
    expect(bar).toContain("flex-wrap: wrap");
    expect(bar).not.toContain("overflow-x");
  });
});
