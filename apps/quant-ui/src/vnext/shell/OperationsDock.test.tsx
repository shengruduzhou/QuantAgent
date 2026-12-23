import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import type { JobSummary } from "../../api/types";
import type { OperationsHealthView } from "../../hooks/useOperationsHealth";
import { OperationsDock } from "./OperationsDock";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const healthy = { status: "healthy" } as OperationsHealthView;

function job(over: Partial<JobSummary> = {}): JobSummary {
  return {
    id: "job_1", type: "strategy-pipeline", status: "rejected", commandId: "run-full-real-training-v7", createdAt: "2026-08-01T03:41:05Z",
    message: "候选组合被过拟合治理闸门否决", outputPaths: ["runtime/reports/strategy_studio/a/runs/run_60fc97979229"], ...over,
  };
}

function renderDock(jobs: JobSummary[], openPath = vi.fn()): ReturnType<typeof vi.fn> {
  const calls = vi.fn(async (_url: string | URL | Request, _init?: RequestInit) => new Response(JSON.stringify({ status: "ready", data: {}, issues: [] }), { headers: { "Content-Type": "application/json" } }));
  vi.stubGlobal("fetch", calls);
  render(
    <QueryClientProvider client={new QueryClient()}>
      <OperationsDock open tab="tasks" size={300} jobs={jobs} operations={healthy} setTab={vi.fn()} toggle={vi.fn()} setSize={vi.fn()} openPath={openPath} />
    </QueryClientProvider>,
  );
  return calls;
}

test("a rejected study reads as a conclusion and links to its run", () => {
  const openPath = vi.fn();
  renderDock([job()], openPath);
  expect(screen.getByRole("listitem")).toHaveTextContent("研究否决策略全流程2026-08-01 11:41 · 候选组合被过拟合治理闸门否决");
  fireEvent.click(screen.getByRole("button", { name: "查看结果" }));
  expect(openPath).toHaveBeenCalledWith("/runs?run=run_60fc97979229");
});

test("a finished job says how long it took, not the worker's internal note", () => {
  renderDock([job({ status: "succeeded", message: "completed; runtime catalog invalidated", elapsedSeconds: 95 })]);
  expect(screen.getByRole("listitem")).toHaveTextContent("完成策略全流程2026-08-01 11:41 · 用时 1 分 35 秒");
  expect(screen.getByRole("listitem")).not.toHaveTextContent("catalog");
});

test("deleting a job and its outputs needs a second, explicit click", async () => {
  const calls = renderDock([job({ status: "failed", canRetry: true })]);
  fireEvent.click(screen.getByRole("button", { name: "删除" }));
  expect(calls).not.toHaveBeenCalled();
  const confirm = screen.getByRole("group", { name: "确认删除" });
  expect(confirm).toHaveTextContent("记录、日志和产物，不能恢复");
  fireEvent.click(within(confirm).getByRole("button", { name: "保留" }));
  expect(screen.queryByRole("group", { name: "确认删除" })).not.toBeInTheDocument();
  expect(calls).not.toHaveBeenCalled();

  fireEvent.click(screen.getByRole("button", { name: "删除" }));
  fireEvent.click(screen.getByRole("button", { name: "确认删除" }));
  await waitFor(() => expect(calls).toHaveBeenCalledOnce());
  const [url, init] = calls.mock.calls[0];
  expect(String(url)).toContain("/jobs/job_1?deleteOutputs=true");
  expect(init?.method).toBe("DELETE");
});

test("a paused job says it still holds memory, and that deleting it stops it", () => {
  renderDock([job({ status: "paused" })]);
  expect(screen.getByRole("listitem")).toHaveTextContent("进程仍占用内存和显存");
  fireEvent.click(screen.getByRole("button", { name: "删除" }));
  expect(screen.getByRole("group", { name: "确认删除" })).toHaveTextContent("停止任务，并删除它的记录、日志和产物");
});
