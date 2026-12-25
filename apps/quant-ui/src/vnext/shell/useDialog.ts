import { useEffect, useEffectEvent, useRef, type RefObject } from "react";

const STOPS = "a[href], button:not(:disabled):not([tabindex='-1']), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex='0']";

/**
 * Behaviour of an open dialog: Tab stays inside, Escape closes it wherever the
 * focus is, and closing gives the focus back to the control that opened it.
 */
export function useDialog<T extends HTMLElement>(open: boolean, close: () => void): RefObject<T | null> {
  const box = useRef<T>(null);
  const dismiss = useEffectEvent(close);

  useEffect(() => {
    if (!open) return undefined;
    const opener = document.activeElement as HTMLElement | null;
    const key = (event: KeyboardEvent): void => {
      if (event.key === "Escape") dismiss();
      if (event.key !== "Tab") return;
      const stops = [...(box.current?.querySelectorAll<HTMLElement>(STOPS) ?? [])];
      const at = stops.indexOf(document.activeElement as HTMLElement);
      const leaving = at < 0 || (event.shiftKey ? at === 0 : at === stops.length - 1);
      if (!leaving) return;
      event.preventDefault();
      stops.at(event.shiftKey ? -1 : 0)?.focus();
    };
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("keydown", key);
      if (document.activeElement === document.body && opener?.isConnected) opener.focus();
    };
  }, [open]);

  return box;
}
