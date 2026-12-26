/** Where the panes of the stock chart stand, in pixels. The chart grows with its panes and the page scrolls. */

/** The least height of the price plot, of the volume plot and of a formula's pane; a phone takes the second of each. A
 *  formula keeps room above and below its lines for the words of its marks (64), so that its lines have 130 (110). */
const LEAST = { main: [300, 220], volume: [80, 80], formula: [194, 174] } as const;
/** More formulas than this and the volume do not stand under the candles. */
export const MOST_PANES = 3;
const DATES = 22;
const SLIDER = 26;
const GAP = 6;
/** Half the height of an axis label: the highest one stands on the upper edge of its plot and would run into the title. */
const LABEL = 8;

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
  const below = volume !== null ? volume + LABEL + LEAST.volume[size] + GAP : formulas.length ? 0 : SLIDER;
  // a tall screen does not stretch the price past what is read at a glance
  const main = Math.min(640, Math.max(LEAST.main[size], Math.floor(room) - head - LABEL - DATES - below));
  let next = head + LABEL + main + DATES;
  const pane = (title: number, height: number): Pane => {
    const placed = { title: next, head: title, top: next + title + LABEL, height };
    next += title + LABEL + height + GAP;
    return placed;
  };
  const panes = [...(volume === null ? [] : [pane(volume, LEAST.volume[size])]), ...formulas.map((title) => pane(title, LEAST.formula[size]))];
  return { height: next + SLIDER, main: { title: 0, head, top: head + LABEL, height: main }, panes };
}
