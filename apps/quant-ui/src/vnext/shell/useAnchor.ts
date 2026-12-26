import { useEffect, useRef, type RefObject } from "react";
import { useLocation, useNavigationType } from "react-router-dom";
import { bring, placeOf } from "../workbench/bring";

const linksTo = (box: HTMLElement, href: string | null): HTMLElement[] => [...box.querySelectorAll<HTMLElement>("a[href]")].filter((link) => link.getAttribute("href") === href);

/**
 * Brings the reader to the block the address names, such as /governance#first-read, and marks it for a moment.
 * The way back leads to the link that was followed, where it stood: a page builds itself up again and would show its top.
 */
export function useAnchor(pane: RefObject<HTMLElement | null>): void {
  const { hash, key } = useLocation(); // a second click on the same link has a new key
  const back = useNavigationType() === "POP";
  /** By the entry of the history that was left: the link, which one of several with this address, and its place. */
  const followed = useRef(new Map<string, { href: string | null; nth: number; at: number[] }>());
  useEffect(() => {
    const box = pane.current;
    if (!box) return undefined;
    const remember = ({ target }: MouseEvent): void => {
      const link = (target as Element).closest<HTMLElement>("a[href]");
      if (!link) return;
      const href = link.getAttribute("href");
      followed.current.set(key, { href, nth: linksTo(box, href).indexOf(link), at: placeOf(link) });
    };
    box.addEventListener("click", remember, true);
    const left = back ? followed.current.get(key) : undefined;
    const stop = left ? bring(box, () => linksTo(box, left.href)[left.nth] ?? null, { at: left.at, mark: true })
      : hash.length < 2 ? undefined
        : bring(box, () => {
          // Within this pane: the other one may show the same page, with the same ids.
          return box.querySelector<HTMLElement>(`[id="${hash.slice(1).replace(/["\\]/g, "\\$&")}"]`);
        }, { mark: true });
    return () => {
      box.removeEventListener("click", remember, true);
      stop?.();
    };
  }, [back, hash, key, pane]);
}
