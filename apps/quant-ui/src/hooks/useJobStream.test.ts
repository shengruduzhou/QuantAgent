import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, cleanup, renderHook } from "@testing-library/react";
import { createElement, type ReactNode } from "react";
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
  const client = new QueryClient();
  const again = vi.spyOn(client, "invalidateQueries");
  const { result } = renderHook(() => useJobStream("job_1"), { wrapper: ({ children }: { children: ReactNode }) => createElement(QueryClientProvider, { client }, children) });
  const source = MockEventSource.latest;
  act(() => { source.onopen?.(); source.send("log", { line: "epoch 1" }); source.send("status", { status: "running" }); });
  act(() => source.onerror?.());
  expect(result.current).toMatchObject({ error: "实时流暂时断开；任务仍可在任务中心查询。" });
  // The browser reconnects by itself, with the last id, and the server goes on from there.
  act(() => { source.onopen?.(); source.send("log", { line: "epoch 2" }); source.send("status", { status: "running" }); });
  expect(result.current).toMatchObject({ error: "", lines: ["epoch 1", "epoch 2"] });
  // The stream says no more about the job than that its state is another one: the job is then read again where every page reads it.
  expect(again).toHaveBeenCalledTimes(3);
  act(() => source.send("status", { status: "succeeded" }));
  expect(again).toHaveBeenCalledTimes(6);
  expect(source.close).toHaveBeenCalledOnce();
});
