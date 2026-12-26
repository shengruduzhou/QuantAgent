import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useRef } from "react";
import { Link, MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { useAnchor } from "./useAnchor";

/** Where the block stands on the page, below what has loaded so far. */
let top = 0;

beforeEach(() => {
  top = 300;
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
    const pane = document.getElementById("pane");
    return { top: this.id === "block" ? top - (pane?.scrollTop ?? 0) : 0 } as DOMRect;
  });
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

function Page({ loaded }: { loaded: boolean }): JSX.Element {
  const pane = useRef<HTMLElement>(null);
  useAnchor(pane);
  return <main ref={pane} id="pane" style={{ overflowY: "auto" }}><Link to="/page#block">go</Link>{loaded ? <section id="block">the block</section> : null}<p id="grows" /></main>;
}
const show = (loaded: boolean, at = "/page#block"): ((loaded: boolean) => void) => {
  const page = (now: boolean): JSX.Element => <MemoryRouter initialEntries={[at]}><Page loaded={now} /></MemoryRouter>;
  const view = render(page(loaded));
  return (now) => view.rerender(page(now));
};
const grow = async (to: number): Promise<void> => {
  top = to;
  await act(async () => document.getElementById("grows")!.append("more")); // the observer runs after the change
};
const scrolled = (): number => document.getElementById("pane")!.scrollTop;

test("the block an address names comes into view once it has loaded, with the focus, and stays there while the page grows", async () => {
  const load = show(false);
  expect(scrolled()).toBe(0);
  load(true);
  await waitFor(() => expect(screen.getByText("the block")).toHaveFocus());
  expect(scrolled()).toBe(292);
  await grow(500);
  expect(scrolled()).toBe(492);
});

test("a reader who does something is not pulled back", async () => {
  show(true);
  expect(scrolled()).toBe(292);
  fireEvent.wheel(window);
  await grow(500);
  expect(scrolled()).toBe(292);
});

test("a second click on the same link goes there again; an address without a block leaves the page where it is", () => {
  show(true, "/page");
  expect(scrolled()).toBe(0);
  fireEvent.click(screen.getByText("go"));
  expect(scrolled()).toBe(292);
  document.getElementById("pane")!.scrollTop = 0;
  fireEvent.click(screen.getByText("go"));
  expect(scrolled()).toBe(292);
});

test("nothing keeps listening once the page is left", () => {
  const removed = vi.spyOn(window, "removeEventListener");
  show(true);
  cleanup();
  expect(removed.mock.calls.map(([act]) => act)).toEqual(expect.arrayContaining(["wheel", "touchmove", "pointerdown", "keydown"]));
});
