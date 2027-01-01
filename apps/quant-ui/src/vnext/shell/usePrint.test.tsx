import { cleanup, render } from "@testing-library/react";
import { afterEach, expect, test } from "vitest";
import { usePrint } from "./usePrint";

afterEach(cleanup);

function Page(): JSX.Element {
  usePrint();
  return <div className="vnext-shell theme-night"><details><summary>a</summary>b</details><details open><summary>c</summary>d</details><details data-print="leave"><summary>e</summary>f</details></div>;
}

test("printing opens every fold and uses the pale theme, then puts both back", () => {
  const { container } = render(<Page />);
  const shell = container.querySelector(".vnext-shell")!;
  const open = (): boolean[] => [...container.querySelectorAll("details")].map((fold) => fold.open);
  window.dispatchEvent(new Event("beforeprint"));
  window.dispatchEvent(new Event("beforeprint"));
  expect([open(), shell.className]).toEqual([[true, true, false], "vnext-shell theme-day"]);
  window.dispatchEvent(new Event("afterprint"));
  expect([open(), shell.className]).toEqual([[false, true, false], "vnext-shell theme-night"]);
});
