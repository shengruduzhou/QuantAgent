import { useEffect, useRef, useState } from "react";

/** What a reader does to take over the page. */
const ACTS = ["wheel", "touchmove", "pointerdown", "keydown"] as const;
const SETTLED_MS = 5_000;
const GAP = 8;
/** As much of a block as a reader notices: its title and the first lines. */
const NOTICED = 160;
/** What the shell puts every page into. Two of them can stand side by side, with the same page in both. */
const PANE = ".vnext-workspace-pane";

/** What scrolls the page: its pane, and in a low window the whole shell. */
function scrollerOf(block: HTMLElement): HTMLElement | null {
  let box = block.parentElement;
  while (box && !/auto|scroll/.test(getComputedStyle(box).overflowY)) box = box.parentElement;
  return box;
}

/**
 * Brings a block of the page into view and gives it the focus. A page loads bit by bit, so `find` is asked again and the block kept in place
 * until the page has settled or the reader acts. Returns what ends it.
 * `pressed`: the reader has just opened the block. Then nothing moves where it already shows, and the way to it can be seen.
 */
export function bring(page: HTMLElement, find: () => HTMLElement | null, pressed = false): () => void {
  let focused: HTMLElement | null = null;
  const align = (): void => {
    const block = find();
    const box = block && scrollerOf(block);
    if (!block || !box) return;
    const [frame, place] = [box.getBoundingClientRect(), block.getBoundingClientRect()];
    if (pressed && Math.min(place.bottom, frame.bottom) - Math.max(place.top, frame.top) >= Math.min(place.height, NOTICED)) return;
    const seen = pressed && !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    box.scrollTo({ top: box.scrollTop + place.top - frame.top - GAP, behavior: seen ? "smooth" : "auto" });
    if (block === focused) return;
    focused = block;
    block.tabIndex = -1;
    block.focus({ preventScroll: true });
  };
  const changes = new MutationObserver(align);
  const stop = (): void => {
    changes.disconnect();
    window.clearTimeout(settled);
    ACTS.forEach((act) => window.removeEventListener(act, stop));
  };
  const settled = window.setTimeout(stop, SETTLED_MS);
  changes.observe(page, { childList: true, subtree: true, characterData: true });
  ACTS.forEach((act) => window.addEventListener(act, stop, { passive: true }));
  align();
  return stop;
}

/**
 * What a press opens can stand far below it: the detail of a list on a phone, the stocks of an industry on every screen.
 * `block` is the id it has on the page. Once `shown` is what was pressed, the reader is brought there; a page that loads with it open is left alone.
 */
export function useOpened(block: string | undefined, shown: string | null | undefined): (name: string, from: Element) => void {
  const [press, setPress] = useState<{ name: string; pane: HTMLElement } | null>(null);
  const done = useRef(press);
  useEffect(() => {
    if (!block || !press || press === done.current || press.name !== shown) return undefined;
    done.current = press;
    return bring(press.pane, () => press.pane.querySelector<HTMLElement>(`#${block}`), true);
  }, [block, press, shown]);
  return (name, from) => setPress({ name, pane: from.closest<HTMLElement>(PANE) ?? document.body });
}
