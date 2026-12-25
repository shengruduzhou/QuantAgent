import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, expect, test, vi } from "vitest";
import type { EventEnvelope } from "../api/types";
import { useJobEvents } from "./useJobEvents";
import { useJobs } from "./useJobs";


class MockWebSocket {
  static instances: MockWebSocket[] = [];

  readonly url: string;
  readyState = 0;
  onopen: ((event: Event) => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;

  constructor(url: string | URL) {
    this.url = String(url);
    MockWebSocket.instances.push(this);
  }

  open(): void {
    this.readyState = 1;
    this.onopen?.(new Event("open"));
  }

  emit(value: EventEnvelope): void {
    this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(value) }));
  }

  serverClose(): void {
    this.readyState = 3;
    this.onclose?.(new CloseEvent("close", { code: 1012, reason: "restart" }));
  }

  close(code = 1000, reason = ""): void {
    if (this.readyState === 3) return;
    this.readyState = 3;
    this.onclose?.(new CloseEvent("close", { code, reason }));
  }
}


function envelope(eventType: string, payload: Record<string, unknown>): EventEnvelope {
  return {
    schemaVersion: "quantagent.event.v1",
    eventId: "evt_fixture",
    eventType,
    topic: "jobs",
    occurredAt: "2026-07-22T00:00:00.000+00:00",
    source: "test",
    sequence: 1,
    payload,
  };
}


function Probe(): JSX.Element {
  const state = useJobEvents(true);
  const jobs = useJobs().data?.data;
  return <><div data-testid="connection">{state.status}</div><p>{jobs?.map((job) => `${job.message} ${job.standing}`).join()}</p></>;
}


afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  MockWebSocket.instances = [];
});


test("an event makes the page read the jobs again, and never brings a job of its own", async () => {
  vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket);
  const served = vi.fn(async () => new Response(JSON.stringify({ status: "ready", data: [{ id: "job_1", status: "succeeded", message: "Finished", standing: "withdrawn" }], issues: [] })));
  vi.stubGlobal("fetch", served);
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><Probe /></QueryClientProvider>);
  expect(await screen.findByText("Finished withdrawn")).toBeInTheDocument();
  const [socket] = MockWebSocket.instances;
  act(() => socket.open());
  for (const [reads, event] of [["system.snapshot", { jobs: [{ id: "job_1", status: "succeeded", commandId: "x", message: "已完成" }] }], ["job.status", { job: { id: "job_1", status: "succeeded", commandId: "x", message: "已完成" } }], ["stream.gap", {}]].map((event, index) => [index + 2, event] as const)) {
    act(() => socket.emit(envelope(event[0] as string, event[1] as Record<string, unknown>)));
    await waitFor(() => expect(served).toHaveBeenCalledTimes(reads));
    expect(screen.getByText("Finished withdrawn")).toBeInTheDocument(); // in the reader's language, with what the run is worth
  }
  act(() => socket.emit(envelope("system.heartbeat", {})));
  expect(served).toHaveBeenCalledTimes(4);
});


test("the job event stream reconnects after a disconnect", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket);
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const view = render(
    <QueryClientProvider client={queryClient}>
      <Probe />
    </QueryClientProvider>,
  );

  expect(MockWebSocket.instances).toHaveLength(1);
  expect(MockWebSocket.instances[0].url).toContain("/api/events/ws?topics=jobs");
  act(() => MockWebSocket.instances[0].open());
  expect(screen.getByTestId("connection")).toHaveTextContent("live");

  act(() => MockWebSocket.instances[0].serverClose());
  expect(screen.getByTestId("connection")).toHaveTextContent("reconnecting");
  await act(async () => {
    vi.advanceTimersByTime(1_000);
    await Promise.resolve();
  });
  expect(MockWebSocket.instances).toHaveLength(2);

  view.unmount();
});
