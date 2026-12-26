/** Where the panes of the stock chart stand, in pixels. The chart grows with its panes and the page scrolls. */

/** The least height of the price plot, of the volume plot and of a formula's plot; a phone takes the second of each. */
const LEAST = { main: [300, 220], volume: [80, 80], formula: [130, 110] } as const;
/** More formulas than this and the volume do not stand under the candles. */
export const MOST_PANES = 3;
const DATES = 22;
const SLIDER = 26;
const GAP = 6;

export interface Pane {
  /** The top and height of the title, which holds the values of the pointed day, above the plot. */
  title: number;
  head: number;
  /** The top and height of the plot under it. */
  top: number;
  height: number;
}

/**
 * The price plot takes what the window has left once the volume under it is whole (`room`: what the window has for the
 * chart when the page opens), and at least its own minimum; every formula's pane stands below at its own height.
 * `head`, `volume` and `formulas` are the heights of the titles; `volume` null: no volume pane.
 */
export function chartLayout(room: number, head: number, volume: number | null, formulas: number[], compact: boolean): { height: number; main: Pane; panes: Pane[] } {
  const size = compact ? 1 : 0;
  const below = volume !== null ? volume + LEAST.volume[size] + GAP : formulas.length ? 0 : SLIDER;
  const main = Math.max(LEAST.main[size], Math.floor(room) - head - DATES - below);
  let next = head + main + DATES;
  const pane = (title: number, height: number): Pane => {
    const placed = { title: next, head: title, top: next + title, height };
    next += title + height + GAP;
    return placed;
  };
  const panes = [...(volume === null ? [] : [pane(volume, LEAST.volume[size])]), ...formulas.map((title) => pane(title, LEAST.formula[size]))];
  return { height: next + SLIDER, main: { title: 0, head, top: head, height: main }, panes };
}
