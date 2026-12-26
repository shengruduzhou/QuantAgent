import { useEffect, useRef, useState } from "react";

/** What a reader does to take over the page. */
const ACTS = ["wheel", "touchmove", "pointerdown", "keydown"] as const;
const SETTLED_MS = 5_000;
const MARKED_MS = 2_400;
const GAP = 8;
/** As much of a block as a reader notices: its title and the first lines. */
const NOTICED = 160;
/** What the shell puts every page into. Two of them can stand side by side, with the same page in both. */
const PANE = ".vnext-workspace-pane";

/** What can scroll around an element, from the inside out: a table in its own box, the pane, and in a low window the whole shell. */
function scrollersOf(block: HTMLElement): HTMLElement[] {
  const boxes: HTMLElement[] = [];
  for (let box = block.parentElement; box; box = box.parentElement) if (/auto|scroll/.test(getComputedStyle(box).overflowY)) boxes.push(box);
  return boxes;
}

const below = (block: HTMLElement, box: HTMLElement): number => block.getBoundingClientRect().top - box.getBoundingClientRect().top;

/** How far below the upper edge of everything that scrolls around it an element stands. */
export const placeOf = (block: HTMLElement): number[] => scrollersOf(block).map((box) => below(block, box));

/** Whether so much of a block shows that a reader sees it. */
function shows(block: HTMLElement, box: HTMLElement): boolean {
  const [frame, place] = [box.getBoundingClientRect(), block.getBoundingClientRect()];
  return Math.min(place.bottom, frame.bottom) - Math.max(place.top, frame.top) >= Math.min(place.height, NOTICED);
}

/** How much of a box its own fixed header covers: the second pane has one. */
const covered = (box: HTMLElement): number => box.querySelector(":scope > .vnext-split-header")?.getBoundingClientRect().height ?? 0;

/**
 * Brings a block of the page into view and gives it the focus. A page loads bit by bit, so `find` is asked again and the block kept in place
 * until the page has settled or the reader acts. Returns what ends it.
 * `pressed`: the reader has just opened the block. Then nothing moves where it already shows, and the way to it can be seen.
 * `at`: where it is to stand, as `placeOf` gave it; without that at the top. `mark`: it is marked for a moment, a row among many.
 */
export function bring(page: HTMLElement, find: () => HTMLElement | null, { pressed = false, at = [], mark = false }: { pressed?: boolean; at?: number[]; mark?: boolean } = {}): () => void {
  let focused: HTMLElement | null = null;
  const align = (): void => {
    const block = find();
    const boxes = block ? scrollersOf(block) : [];
    if (!block || !boxes.length || (pressed && boxes.every((box) => shows(block, box)))) return;
    const seen = pressed && !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    // Only the last one can move for all to see: where the block stands in it is known once the inner ones have moved.
    boxes.forEach((box, index) => box.scrollTo({ top: box.scrollTop + below(block, box) - (at[index] ?? GAP + covered(box)), behavior: seen && index === boxes.length - 1 ? "smooth" : "auto" }));
    if (block === focused) return;
    focused = block;
    if (block.tabIndex < 0) block.tabIndex = -1; // a link or a button keeps its place among the others
    block.focus({ preventScroll: true });
    if (!mark) return;
    block.dataset.arrived = "";
    window.setTimeout(() => delete block.dataset.arrived, MARKED_MS);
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

const paneOf = (from: Element): HTMLElement => from.closest<HTMLElement>(PANE) ?? document.body;

/** Takes the reader back to a control of the page, a third of the way down: what stands around it shows as well. */
export function backTo(from: Element, control: string): void {
  const pane = paneOf(from);
  bring(pane, () => pane.querySelector<HTMLElement>(control), { at: [pane.clientHeight / 3] });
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
    return bring(press.pane, () => press.pane.querySelector<HTMLElement>(`#${block}`), { pressed: true });
  }, [block, press, shown]);
  return (name, from) => setPress({ name, pane: paneOf(from) });
}
