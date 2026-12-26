import { useEffect, type RefObject } from "react";
import { useLocation } from "react-router-dom";

/** What a reader does to take over the page. */
const ACTS = ["wheel", "touchmove", "pointerdown", "keydown"] as const;
const SETTLED_MS = 5_000;
const GAP = 8;

/**
 * Brings the reader to the block the address names, such as /governance#first-read, and gives it the focus.
 * The blocks above it load one after the other, so it is kept in place until the page has settled or the reader acts.
 */
export function useAnchor(pane: RefObject<HTMLElement | null>): void {
  const { hash, key } = useLocation(); // a second click on the same link has a new key
  useEffect(() => {
    const box = pane.current;
    if (!box || hash.length < 2) return undefined;
    let found: HTMLElement | null = null;
    const align = (): void => {
      const block = document.getElementById(hash.slice(1));
      if (!block || !box.contains(block)) return;
      box.scrollTop += block.getBoundingClientRect().top - box.getBoundingClientRect().top - GAP;
      if (block === found) return;
      found = block;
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
    changes.observe(box, { childList: true, subtree: true, characterData: true });
    ACTS.forEach((act) => window.addEventListener(act, stop, { passive: true }));
    align();
    return stop;
  }, [hash, key, pane]);
}
