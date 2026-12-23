import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import type { JobSummary } from "../../api/types";
import { JobControls } from "./JobControls";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function show(status: string, over: Partial<JobSummary> = {}): string[] {
  const job = { id: "job_1", type: "data", status, commandId: "data-manager-transfer", createdAt: "2026-12-23T01:00:00Z", message: "", outputPaths: [], ...over } as JobSummary;
  render(<QueryClientProvider client={new QueryClient()}><JobControls job={job} /></QueryClientProvider>);
  return screen.queryAllByRole("button").map((button) => button.textContent ?? "");
}

test.each([
  ["queued", {}, ["停止"]],
  ["running", {}, ["暂停", "停止"]],
  ["paused", {}, ["继续", "停止"]],
  ["succeeded", {}, []],
  // A conclusion or a refused setup would end the same way again.
  ["rejected", { canRetry: false }, []],
  ["failed", { canRetry: true }, ["重试"]],
])("a %s job offers only what the server accepts", (status, over, expected) => {
  expect(show(status, over)).toEqual(expected);
});

test("a control calls its own route and shows why the server refused", async () => {
  const calls = vi.fn(async (_url: string | URL | Request, _init?: RequestInit) => new Response(JSON.stringify({ detail: "job job_1 is queued, only a running job can be paused" }), { status: 409 }));
  vi.stubGlobal("fetch", calls);
  show("running");
  fireEvent.click(screen.getByRole("button", { name: "暂停" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("only a running job can be paused");
  expect(String(calls.mock.calls[0][0])).toContain("/jobs/job_1/pause");
});
