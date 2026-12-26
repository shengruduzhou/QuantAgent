/** Where the panes of the stock chart stand, in pixels, so that the whole of it fits the window. */

/** The least height of the chart. */
const LEAST = 480;
/** The least height of a pane under the candles, title line and all. */
const PANE = 70;
/** More than these do not fit under the candles. */
export const MOST_PANES = 3;
const DATES = 22;
const SLIDER = 26;
const GAP = 4;

export interface Pane {
  /** The top of the title line, which holds the values of the pointed day. */
  title: number;
  /** The top and height of the plot under it. */
  top: number;
  height: number;
}

/**
 * The candles take at least half; the panes under them share the rest, each at least 70 px. `room` is what the window has
 * for the chart; `head` and `row` are the heights of the title lines of the candles and of a pane.
 */
export function chartLayout(room: number, panes: number, head: number, row: number): { height: number; main: Pane; panes: Pane[] } {
  const least = Math.max(PANE, row + 48);
  const height = Math.max(LEAST, Math.floor(room), 2 * (panes * least + DATES + SLIDER));
  const each = panes ? Math.max(least, Math.min(Math.floor((height * 0.48 - DATES - SLIDER) / panes), Math.floor(height * 0.22))) : 0;
  const main = height - DATES - SLIDER - panes * each;
  return {
    height,
    main: { title: 0, top: head, height: main - head },
    panes: Array.from({ length: panes }, (_, index) => {
      const title = main + DATES + index * each;
      return { title, top: title + row, height: each - row - GAP };
    }),
  };
}
