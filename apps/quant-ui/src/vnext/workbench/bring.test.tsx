import { act, cleanup, fireEvent, render, screen, within, waitFor } from "@testing-library/react";
import { useState } from "react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { farBelow } from "../../test/farBelow";
import { backTo, bring, useOpened } from "./bring";

const scrolled = vi.fn();
beforeEach(() => {
  scrolled.mockReset();
  vi.spyOn(Element.prototype, "scrollTo").mockImplementation(function (this: Element, to?: ScrollToOptions | number) {
    this.scrollTop = (to as ScrollToOptions).top ?? 0;
    scrolled((to as ScrollToOptions).behavior);
  });
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function List({ first = "a", late = false }: { first?: string; late?: boolean }): JSX.Element {
  const [shown, setShown] = useState(first);
  const pressed = useOpened("detail", shown);
  const press = (name: string) => (event: React.MouseEvent): void => {
    pressed(name, event.currentTarget); // the address may follow a moment later
    if (late) setTimeout(() => setShown(name)); else setShown(name);
  };
  return (
    <main className="pane vnext-workspace-pane" style={{ overflowY: "auto" }}>
      {["a", "b"].map((name) => <button type="button" key={name} onClick={press(name)}>{name}</button>)}
      <button type="button" onClick={() => setShown("b")}>link</button>
      <section id="detail" key={shown}>{shown}<p id="grows" /></section>
    </main>
  );
}
const pane = (): HTMLElement => document.querySelector<HTMLElement>(".pane")!;
const detail = (): HTMLElement => document.getElementById("detail")!;
const press = (name: string): void => { fireEvent.click(screen.getByRole("button", { name })); };

test("what a press opens far below comes into view with the focus, the item that was already open too", () => {
  farBelow(["detail"]);
  render(<List />);
  press("b");
  expect(detail()).toHaveTextContent("b");
  expect(detail()).toHaveFocus();
  expect(pane().scrollTop).toBe(1_992);
  pane().scrollTop = 0;
  press("b");
  expect(pane().scrollTop).toBe(1_992);
});

test("with the same page twice side by side, the one that was pressed moves", () => {
  farBelow(["detail"]);
  render(<><List /><List /></>);
  const [left, right] = document.querySelectorAll<HTMLElement>(".pane");
  fireEvent.click(within(right).getByRole("button", { name: "b" }));
  expect([left.scrollTop, right.scrollTop]).toEqual([0, 1_992]);
  expect(within(right).getByText("b", { selector: "section" })).toHaveFocus();
});

test("a page that loads with it open, and one that changes for another reason, is left alone", () => {
  farBelow(["detail"]);
  render(<List first="b" />);
  press("a");
  pane().scrollTop = 0;
  screen.getByRole("button", { name: "link" }).focus();
  press("link");
  expect(detail()).toHaveTextContent("b");
  expect([pane().scrollTop, scrolled.mock.calls.length]).toEqual([0, 1]);
  expect(screen.getByRole("button", { name: "link" })).toHaveFocus();
});

test("a loaded page does not move by itself", () => {
  farBelow(["detail"]);
  render(<List first="b" />);
  expect(scrolled).not.toHaveBeenCalled();
  expect(document.body).toHaveFocus();
});

test("beside the list, where it already shows, neither the view nor the focus moves", () => {
  farBelow(["detail"], 100);
  render(<List />);
  screen.getByRole("button", { name: "b" }).focus();
  press("b");
  expect(detail()).toHaveTextContent("b");
  expect(scrolled).not.toHaveBeenCalled();
  expect(screen.getByRole("button", { name: "b" })).toHaveFocus();
});

test("the detail that was open before the press is not taken for the new one", async () => {
  farBelow(["detail"]);
  render(<List late />);
  press("b");
  expect(scrolled).not.toHaveBeenCalled(); // still "a"
  await waitFor(() => expect(detail()).toHaveTextContent("b"));
  await waitFor(() => expect(detail()).toHaveFocus()); // an effect runs a moment after the page shows what it belongs to
});

test("content that arrives late is brought back into view, until the reader acts", async () => {
  farBelow(["detail"], 100);
  render(<List />);
  press("b");
  farBelow(["detail"]);
  await act(async () => document.getElementById("grows")!.append("more")); // the observer runs after the change
  expect(pane().scrollTop).toBe(1_992);
  pane().scrollTop = 0;
  fireEvent.wheel(window);
  await act(async () => document.getElementById("grows")!.append("more"));
  expect(pane().scrollTop).toBe(0);
});

test("after five seconds the page has settled, and what still arrives moves nothing", async () => {
  vi.useFakeTimers();
  try {
    farBelow(["detail"]);
    render(<List />);
    press("b");
    const arrivesAfter = async (ms: number): Promise<number> => {
      vi.advanceTimersByTime(ms);
      pane().scrollTop = 0;
      await act(async () => document.getElementById("grows")!.append("more"));
      return pane().scrollTop;
    };
    expect(await arrivesAfter(4_900)).toBe(1_992);
    expect(await arrivesAfter(200)).toBe(0);
  } finally {
    vi.useRealTimers();
  }
});

test.each([[false, "smooth"], [true, "auto"]])("the way there can be seen, unless the reader wants less motion (%s)", (reduce, behavior) => {
  vi.stubGlobal("matchMedia", (query: string) => ({ matches: reduce && query.includes("reduced-motion") }));
  farBelow(["detail"]);
  render(<List />);
  press("b");
  expect(scrolled.mock.calls).toEqual([[behavior]]);
});

test("a row in a table that scrolls sideways takes the page along", () => {
  // The browser calls the box of a wide table a scroller in both directions. It was moved instead of the page, and nothing happened.
  render(<main className="pane vnext-workspace-pane" style={{ overflowY: "auto" }}><div data-testid="table" style={{ overflowY: "auto" }}><p id="row">row</p></div></main>);
  screen.getByTestId("table").scrollTo = () => undefined; // it has nothing to scroll
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    return { top: this === pane() ? 0 : (this.id === "row" ? 2_000 : 1_900) - pane().scrollTop } as DOMRect;
  });
  bring(pane(), () => document.getElementById("row"))();
  expect(pane().scrollTop).toBe(1_992);
  expect(screen.getByText("row")).toHaveFocus();
});

test("the way back to a control leaves a third of the page above it, and the control where Tab finds it", () => {
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(900);
  farBelow(["there"]);
  render(<main className="pane vnext-workspace-pane" style={{ overflowY: "auto" }}><a id="there" href="/there">there</a><button type="button" onClick={(event) => backTo(event.currentTarget, "#there")}>back</button></main>);
  press("back");
  expect(pane().scrollTop).toBe(1_700);
  expect(screen.getByRole("link", { name: "there" })).toHaveFocus();
  expect(screen.getByRole("link", { name: "there" })).not.toHaveAttribute("tabindex");
});

test("in a low window the shell scrolls, not the pane", () => {
  farBelow(["detail"]);
  render(<div data-testid="shell" style={{ overflowY: "auto" }}><List /></div>);
  pane().style.overflowY = "visible";
  press("b");
  expect([screen.getByTestId("shell").scrollTop > 0, pane().scrollTop]).toEqual([true, 0]);
});
