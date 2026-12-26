import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { DataTable, type Column } from "./DataTable";

interface Run { id: string; name: string; period: string; excess: string }
const RUNS: Run[] = [{ id: "a", name: "质量因子", period: "2024 至 2026", excess: "+2.26" }, { id: "b", name: "等权", period: "2024 至 2026", excess: "—" }];
const COLUMNS: Array<Column<Run>> = [
  { header: "名称", cell: ({ name }) => name },
  { header: "区间", minor: true, short: true, cell: ({ period }) => period },
  { header: "超额", numeric: true, cell: ({ excess }) => excess },
];

/** jsdom lays nothing out: give the box a width, and its content the width it asks for. */
function laidOut(width: number, content = width): void {
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(width);
  vi.spyOn(HTMLElement.prototype, "scrollWidth", "get").mockReturnValue(content);
}
const show = (props: Partial<Parameters<typeof DataTable<Run>>[0]> = {}) => render(<DataTable label="回测" rows={RUNS} rowKey={({ id }) => id} columns={COLUMNS} {...props} />);

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

test("with room, every column stands and the box is no stop for the keyboard", () => {
  laidOut(1100);
  show();
  expect(screen.getAllByRole("columnheader").map((cell) => cell.textContent)).toEqual(["名称", "区间", "超额"]);
  expect(screen.queryByRole("group")).toBeNull();
});

test("without room, a minor column moves under the name and says what it is", () => {
  laidOut(772, 1120);
  show();
  expect(screen.getAllByRole("columnheader").map((cell) => cell.textContent)).toEqual(["名称", "超额"]);
  expect(screen.getByRole("rowheader", { name: "质量因子 区间 2024 至 2026" })).toBeInTheDocument();
});

test("what is still wider scrolls: it fades on the right until the end, and the keyboard reaches it", () => {
  laidOut(772, 1120);
  show({ columns: COLUMNS.map((column) => ({ ...column, minor: false })) });
  const box = screen.getByRole("group", { name: "回测" });
  expect(box).toHaveAttribute("tabindex", "0");
  expect(box).toHaveAttribute("data-more");
  box.scrollLeft = 1120 - 772;
  fireEvent.scroll(box);
  expect(box).not.toHaveAttribute("data-more");
});

test("a closed table no longer watches its width", () => {
  const watches = vi.spyOn(ResizeObserver.prototype, "observe");
  const stops = vi.spyOn(ResizeObserver.prototype, "disconnect");
  const { unmount } = show();
  expect(watches).toHaveBeenCalled();
  expect(stops).not.toHaveBeenCalled();
  unmount();
  expect(stops).toHaveBeenCalledOnce();
});

test("on a phone a row is a card, and a card can be chosen like a row", () => {
  laidOut(360);
  const onSelect = vi.fn();
  show({ onSelect, selected: "a" });
  expect(screen.queryByRole("table")).toBeNull();
  const [first, second] = within(screen.getByRole("list", { name: "回测" })).getAllByRole("listitem");
  expect(first).toHaveTextContent("质量因子区间2024 至 2026超额+2.26");
  expect(within(first).getByRole("button", { pressed: true })).toHaveTextContent("质量因子");
  fireEvent.click(within(second).getByRole("button", { name: "等权" }));
  expect(onSelect.mock.calls).toEqual([["b"]]); // once, not once per element
});

test("a link inside a card leads where it says and chooses no row", () => {
  laidOut(360);
  const onSelect = vi.fn();
  render(<DataTable label="因子" rows={["a"]} rowKey={(row) => row} onSelect={onSelect}
    columns={[{ header: "名称", cell: (row) => row }, { header: <a href="#rank-ic">rank IC</a>, numeric: true, cell: () => "0.05" }]} />);
  fireEvent.click(screen.getByRole("link", { name: "rank IC" }));
  expect(onSelect).not.toHaveBeenCalled();
});

test("a table that asks to stay one does, on a phone too, without its minor columns", () => {
  laidOut(360);
  show({ cards: false });
  expect(within(screen.getByRole("table", { name: "回测" })).getAllByRole("columnheader").map((cell) => cell.textContent)).toEqual(["名称", "超额"]);
});
