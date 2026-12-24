import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { useJobStream } from "./useJobStream";

class MockEventSource extends EventTarget {
  static latest: MockEventSource;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  close = vi.fn();

  constructor(readonly url: string) {
    super();
    MockEventSource.latest = this;
  }

  send(type: string, data: unknown): void {
    this.dispatchEvent(new MessageEvent(type, { data: JSON.stringify(data) }));
  }
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("a short disconnect is over once the stream is back, and no line comes twice", () => {
  vi.stubGlobal("EventSource", MockEventSource);
  const { result } = renderHook(() => useJobStream("job_1"));
  const source = MockEventSource.latest;
  act(() => { source.onopen?.(); source.send("log", { line: "epoch 1" }); });
  act(() => source.onerror?.());
  expect(result.current).toMatchObject({ connected: false, error: "实时流暂时断开；任务仍可在任务中心查询。" });
  // The browser reconnects by itself, with the last id, and the server goes on from there.
  act(() => { source.onopen?.(); source.send("log", { line: "epoch 2" }); });
  expect(result.current).toMatchObject({ connected: true, error: "", lines: ["epoch 1", "epoch 2"] });
  act(() => source.send("status", { status: "succeeded" }));
  expect(source.close).toHaveBeenCalledOnce();
});
