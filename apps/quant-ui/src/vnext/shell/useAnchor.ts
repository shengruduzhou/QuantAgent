import { useEffect, type RefObject } from "react";
import { useLocation } from "react-router-dom";
import { bring } from "../workbench/bring";

/** Brings the reader to the block the address names, such as /governance#first-read. */
export function useAnchor(pane: RefObject<HTMLElement | null>): void {
  const { hash, key } = useLocation(); // a second click on the same link has a new key
  useEffect(() => {
    const box = pane.current;
    if (!box || hash.length < 2) return undefined;
    return bring(box, () => {
      const block = document.getElementById(hash.slice(1));
      return box.contains(block) ? block : null;
    });
  }, [hash, key, pane]);
}
