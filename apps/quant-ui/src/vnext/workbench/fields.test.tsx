import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { NumberField, NumbersField, TextField } from "./fields";

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
});

test("a range below zero shows a minus sign, and a hyphen is still what one types", () => {
  const commit = vi.fn();
  render(<NumberField label="最低 Sharpe" value={-1} min={-5} max={10} onCommit={commit} />);
  const field = screen.getByRole("textbox", { name: "最低 Sharpe" });
  expect(field).toHaveValue("-1");
  expect(field).toHaveAccessibleDescription("−5 到 10");
  fireEvent.change(field, { target: { value: "-2.5" } });
  fireEvent.blur(field);
  expect(commit).toHaveBeenCalledWith(-2.5);
});

test("a number that is not accepted stays in the field, says so, and changes nothing", () => {
  const commit = vi.fn();
  const field = (value: number): JSX.Element => <NumberField label="持仓数" value={value} whole min={10} max={500} onCommit={commit} />;
  const { rerender } = render(field(30));
  const input = screen.getByRole("textbox", { name: "持仓数" });
  for (const text of ["5000", "20.5", "abc", ""]) {
    fireEvent.change(input, { target: { value: text } });
    expect(input).toBeValid(); // not while it is being typed
    fireEvent.keyDown(input, { key: "Enter" });
    expect(input).toHaveValue(text);
    expect(input).toBeInvalid();
    expect(input).toHaveAccessibleDescription("没有采用：要填 10 到 500 的整数。现在用的仍是 30。");
    expect(screen.getByRole("alert")).toBeInTheDocument();
  }
  fireEvent.focus(input);
  fireEvent.blur(input); // looking at it again changes nothing
  expect(input).toBeInvalid();
  expect(commit).not.toHaveBeenCalled();

  rerender(field(50)); // the page sets another value
  expect(input).toHaveValue("50");
  expect(input).toBeValid();

  fireEvent.change(input, { target: { value: "5" } });
  fireEvent.blur(input);
  fireEvent.change(input, { target: { value: "50" } }); // back to what is in use
  fireEvent.blur(input);
  expect(input).toBeValid();
  expect(input).toHaveAccessibleDescription("10 到 500");
  expect(commit).not.toHaveBeenCalled();
});

test("one wrong entry, and none of a list counts", () => {
  const commit = vi.fn();
  render(<NumbersField label="持仓数量候选" values={[20, 50]} whole min={5} max={500} onCommit={commit} />);
  const input = screen.getByRole("textbox", { name: "持仓数量候选" });
  fireEvent.change(input, { target: { value: "30, 9999" } });
  fireEvent.blur(input);
  expect(input).toHaveValue("30, 9999");
  expect(input).toHaveAccessibleDescription("没有采用：每个都要填 5 到 500 的整数，用逗号隔开。现在用的仍是 20, 50。");
  expect(commit).not.toHaveBeenCalled();
  fireEvent.change(input, { target: { value: "100 30，30" } });
  fireEvent.blur(input);
  expect(commit.mock.calls).toEqual([[[30, 100]]]);
});

test("a long text counts half a second after the last key; a path only when it is finished", () => {
  const [long, path] = [vi.fn(), vi.fn()];
  render(<><TextField label="说明" value="" rows={3} onCommit={long} /><TextField label="路径" value="" onCommit={path} /></>);
  const field = screen.getByLabelText("说明");
  fireEvent.change(field, { target: { value: "写了一半" } });
  act(() => vi.advanceTimersByTime(300));
  fireEvent.change(field, { target: { value: "写完了" } });
  act(() => vi.advanceTimersByTime(499));
  expect(long).not.toHaveBeenCalled();
  act(() => vi.advanceTimersByTime(1));
  expect(long.mock.calls).toEqual([["写完了"]]);

  fireEvent.change(screen.getByLabelText("路径"), { target: { value: "runtime/a" } });
  act(() => vi.advanceTimersByTime(5_000));
  expect(path).not.toHaveBeenCalled();
  fireEvent.blur(screen.getByLabelText("路径"));
  expect(path).toHaveBeenCalledWith("runtime/a");
});
