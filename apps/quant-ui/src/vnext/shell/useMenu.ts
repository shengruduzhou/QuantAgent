import { useEffect, useEffectEvent, useRef, type RefObject } from "react";

/**
 * Behaviour of a popup menu (items carry `role="menuitem…"`): the first or the
 * checked item gets focus, arrows move it, Escape, Tab or a press elsewhere closes the
 * menu, and focus goes back to where it was.
 */
export function useMenu(open: boolean, close: () => void): RefObject<HTMLDivElement | null> {
  const menu = useRef<HTMLDivElement>(null);
  const dismiss = useEffectEvent(close);

  useEffect(() => {
    if (!open) return undefined;
    const opener = document.activeElement as HTMLElement | null;
    const items = (): HTMLElement[] => [...(menu.current?.querySelectorAll<HTMLElement>("[role^='menuitem']") ?? [])];
    (items().find((item) => item.ariaChecked === "true") ?? items()[0])?.focus();
    const press = (event: PointerEvent): void => {
      const target = event.target as Node;
      if (!menu.current?.contains(target) && !opener?.contains(target)) dismiss();
    };
    const key = (event: KeyboardEvent): void => {
      if (event.key === "Escape" || event.key === "Tab") dismiss(); // Tab then goes on from the opener
      const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0;
      if (!step) return;
      event.preventDefault();
      const all = items();
      all[(all.indexOf(document.activeElement as HTMLElement) + step + all.length) % all.length]?.focus();
    };
    window.addEventListener("pointerdown", press);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("pointerdown", press);
      window.removeEventListener("keydown", key);
      if (document.activeElement === document.body && opener?.isConnected) opener.focus();
    };
  }, [open]);

  return menu;
}
