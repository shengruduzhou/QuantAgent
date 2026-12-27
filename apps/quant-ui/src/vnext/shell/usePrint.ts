import { useEffect } from "react";

/** Paper takes what a screen keeps behind a press: every fold opens, and the pale theme is used, whose text is readable
 *  without a background. Both are put back afterwards. The rest of the print form is in styles/shell.css. */
export function usePrint(): void {
  useEffect(() => {
    let restore: (() => void) | undefined;
    const before = (): void => {
      restore?.(); // a browser may announce a print twice
      const folds = [...document.querySelectorAll<HTMLDetailsElement>("details:not([open])")];
      const shell = document.querySelector(".vnext-shell");
      const theme = [...(shell?.classList ?? [])].find((name) => name.startsWith("theme-"));
      folds.forEach((fold) => { fold.open = true; });
      if (theme) shell!.classList.replace(theme, "theme-day");
      restore = () => {
        folds.forEach((fold) => { fold.open = false; });
        if (theme) shell!.classList.replace("theme-day", theme);
        restore = undefined;
      };
    };
    const after = (): void => restore?.();
    window.addEventListener("beforeprint", before);
    window.addEventListener("afterprint", after);
    return () => {
      window.removeEventListener("beforeprint", before);
      window.removeEventListener("afterprint", after);
    };
  }, []);
}
