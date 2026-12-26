import { useState } from "react";

/** Puts a text on the clipboard. Outside https and localhost a browser has no clipboard for a page, and only the old way through a selection works. */
async function toClipboard(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const [field, before] = [document.createElement("textarea"), document.activeElement as HTMLElement | null];
    field.value = text;
    field.style.cssText = "position:fixed;opacity:0";
    document.body.append(field);
    field.focus({ preventScroll: true });
    field.select();
    try {
      return document.execCommand("copy");
    } catch {
      return false;
    } finally {
      field.remove();
      before?.focus({ preventScroll: true });
    }
  }
}

/** What was copied last, by its name, and whether the browser let us. */
export function useCopy(): [copied: { name: string; done: boolean } | null, copy: (text: string, name?: string) => Promise<boolean>] {
  const [copied, setCopied] = useState<{ name: string; done: boolean } | null>(null);
  return [copied, async (text, name = text) => {
    const done = await toClipboard(text);
    setCopied({ name, done });
    return done;
  }];
}
