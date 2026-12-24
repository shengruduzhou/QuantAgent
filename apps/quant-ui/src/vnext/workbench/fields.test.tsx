import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { TextField } from "./fields";

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  cleanup();
  vi.useRealTimers();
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
