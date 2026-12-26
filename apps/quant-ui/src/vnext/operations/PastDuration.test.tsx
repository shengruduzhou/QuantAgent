import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import type { JobSummary } from "../../api/types";
import { PastDuration } from "./PastDuration";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const ran = (elapsedSeconds: number | null, over: Partial<JobSummary> = {}): Partial<JobSummary> =>
  ({ commandId: "train", status: "succeeded", elapsedSeconds, parameters: { symbols_file: "pilot.txt" }, ...over });

function open(jobs: Partial<JobSummary>[] | null): void {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(jobs ? JSON.stringify({ status: "ready", data: jobs, issues: [] }) : "boom", { status: jobs ? 200 : 503, headers: { "Content-Type": "application/json" } })));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <dl><PastDuration command="train" like={(parameters) => Boolean(parameters.symbols_file)} basis="只算试点。" /></dl>
    </QueryClientProvider>,
  );
}

test("the estimate is the median of finished runs of the same command and size, and says how many", async () => {
  open([ran(40), ran(100, { status: "rejected" }), ran(60), ran(70), ran(5, { status: "failed" }), ran(9, { status: "running" }), ran(null), ran(9_000, { parameters: {} }), ran(1, { commandId: "other" })]);
  expect(await screen.findByText(/约/)).toHaveTextContent("约 1 分 5 秒跑完的 4 次运行的中位数，最短 40 秒，最长 1 分 40 秒。只算试点。");
});

test("without a comparable run the time is unknown, and so it is when the jobs cannot be read", async () => {
  open([ran(9_000, { parameters: {} })]);
  expect(await screen.findByText("没有可参照的运行，时间未知")).toBeInTheDocument();
  cleanup();
  open(null);
  expect(await screen.findByText("读不到过去的任务，时间未知")).toBeInTheDocument();
});
