import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useRef } from "react";
import { Link, MemoryRouter, useLocation, useNavigate } from "react-router-dom";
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

test("the block is marked for a moment, and the way back leads to the link that was followed, where it stood", () => {
  vi.useFakeTimers();
  try {
    const PLACES: Record<string, number> = { first: 500, second: 900, block: 300 };
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(function (this: Element) {
      return { top: this.id in PLACES ? PLACES[this.id] - scrolled() : 0 } as DOMRect;
    });
    function Site(): JSX.Element {
      const pane = useRef<HTMLElement>(null);
      const go = useNavigate();
      const list = useLocation().pathname === "/list";
      useAnchor(pane);
      return (
        <>
          <button type="button" onClick={() => go(-1)}>back</button>
          <main ref={pane} id="pane" style={{ overflowY: "auto" }}>
            {list ? ["first", "second"].map((name) => <Link key={name} id={name} to="/page#block">{name}</Link>) : <section id="block">the block</section>}
          </main>
        </>
      );
    }
    render(<MemoryRouter initialEntries={["/list"]}><Site /></MemoryRouter>);
    document.getElementById("pane")!.scrollTop = 600;
    fireEvent.click(screen.getByText("second"));
    expect(scrolled()).toBe(292);
    expect(screen.getByText("the block")).toHaveAttribute("data-arrived");
    act(() => void vi.advanceTimersByTime(3_000));
    expect(screen.getByText("the block")).not.toHaveAttribute("data-arrived");

    fireEvent.click(screen.getByRole("button", { name: "back" }));
    expect(screen.getByText("second")).toHaveFocus(); // the first one leads to the same address
    expect(screen.getByText("second")).not.toHaveAttribute("tabindex");
    expect(scrolled()).toBe(600);
  } finally {
    vi.useRealTimers();
  }
});

test("nothing keeps listening once the page is left", () => {
  const removed = vi.spyOn(window, "removeEventListener");
  show(true);
  cleanup();
  expect(removed.mock.calls.map(([act]) => act)).toEqual(expect.arrayContaining(["wheel", "touchmove", "pointerdown", "keydown"]));
});
