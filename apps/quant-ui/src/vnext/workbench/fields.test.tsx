import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { NumberField, TextField } from "./fields";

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
