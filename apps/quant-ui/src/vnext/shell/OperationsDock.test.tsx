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
  renderDock([job({ runId: "run_60fc97979229" })], openPath);
  expect(screen.getByRole("listitem")).toHaveTextContent("研究否决策略全流程2026-08-01 11:41 · 候选组合被过拟合治理闸门否决");
  fireEvent.click(screen.getByRole("button", { name: "打开这次运行" }));
  expect(openPath).toHaveBeenCalledWith("/runs?run=run_60fc97979229#chosen");
});

test("a job whose run is not registered offers no page, but its cause and the end of its log", () => {
  renderDock([job({
    status: "failed", runId: null,
    failure: { code: "universe", title: "可选的股票太少，挑不出组合", detail: "ValueError: 12 symbols", remediation: "换更大的股票清单。", logTail: ["fold 1", "ValueError: 12 symbols"], exitCode: 1, retryable: false },
  })]);
  expect(screen.queryByRole("button", { name: "打开这次运行" })).toBeNull();
  const more = screen.getByRole("button", { name: "原因和日志" });
  expect(more).toHaveAttribute("aria-expanded", "false");
  fireEvent.click(more);
  const failure = screen.getByRole("region", { name: "失败原因" });
  expect(failure).toHaveTextContent("可选的股票太少，挑不出组合退出码 1下一步换更大的股票清单。");
  expect(within(failure).getByText(/^fold 1/)).toBeVisible();
});

test("a job whose result was withdrawn says how it ended and that its result is void", () => {
  renderDock([job({ status: "succeeded", standing: "withdrawn" })]);
  expect(screen.getByRole("listitem")).toHaveTextContent(/^完成，结果已作废策略全流程/);
});

test("a finished job says how long it took, not the worker's internal note", () => {
  renderDock([job({ status: "succeeded", message: "completed; runtime catalog invalidated", elapsedSeconds: 95 })]);
  expect(screen.getByRole("listitem")).toHaveTextContent("完成策略全流程2026-08-01 11:41 · 用时 1 分 35 秒");
  expect(screen.getByRole("listitem")).not.toHaveTextContent("catalog");
});

test.each([["只删记录", false], ["连文件一起删", true]])("deleting asks first, and %s sends deleteOutputs=%s", async (choice, outputs) => {
  const calls = renderDock([job({ status: "failed", canDeleteOutputs: true })]);
  fireEvent.click(screen.getByRole("button", { name: "删除" }));
  const confirm = screen.getByRole("group", { name: "确认删除" });
  expect(confirm).toHaveTextContent("不能恢复。选“连文件一起删”会删掉 runtime/reports/strategy_studio/a/runs/run_60fc97979229 里的全部内容");
  fireEvent.click(within(confirm).getByRole("button", { name: "保留" }));
  expect(screen.queryByRole("group", { name: "确认删除" })).not.toBeInTheDocument();
  expect(calls).not.toHaveBeenCalled();

  fireEvent.click(screen.getByRole("button", { name: "删除" }));
  fireEvent.click(screen.getByRole("button", { name: choice }));
  await waitFor(() => expect(calls).toHaveBeenCalledOnce());
  const [url, init] = calls.mock.calls[0];
  expect(String(url)).toMatch(new RegExp(`/jobs/job_1\\?deleteOutputs=${outputs}$`));
  expect(init?.method).toBe("DELETE");
});

test("Enter twice on 删除 deletes nothing: focus moves to 保留, and back", () => {
  const calls = renderDock([job({ status: "failed", canDeleteOutputs: true })]);
  screen.getByRole("button", { name: "删除" }).focus();
  fireEvent.click(document.activeElement!);
  expect(screen.getByRole("button", { name: "保留" })).toHaveFocus();
  fireEvent.click(document.activeElement!);
  expect(screen.getByRole("button", { name: "删除" })).toHaveFocus();
  expect(calls).not.toHaveBeenCalled();
});

test("files that cannot be proven to be the job's are not offered for deletion", () => {
  renderDock([job({ status: "failed" })]);
  fireEvent.click(screen.getByRole("button", { name: "删除" }));
  const confirm = screen.getByRole("group", { name: "确认删除" });
  expect(confirm).toHaveTextContent("它写出的文件留在服务器上");
  expect(within(confirm).getAllByRole("button").map((button) => button.textContent)).toEqual(["只删记录", "保留"]);
});

test("a job that has not ended is stopped, not deleted", () => {
  renderDock([job({ status: "paused" })]);
  expect(screen.getByRole("listitem")).toHaveTextContent("进程仍占用内存和显存");
  expect(screen.getByRole("button", { name: "停止" })).toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "删除" })).toBeNull();
});
