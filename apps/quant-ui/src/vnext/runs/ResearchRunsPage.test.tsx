import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { ResearchQuestion } from "../../api/register";
import type { JobSummary, JudgedRun, RunComparison, RunResult } from "../../api/types";
import { REGISTER } from "../../test/register";
import { JOB, RESULT, RUN, WITHDRAWN_RUN } from "../../test/run";
import { ResearchRunsPage } from "./ResearchRunsPage";

vi.mock("../../components/EChart", () => ({ EChart: () => <div data-testid="chart" /> }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

interface Scenario { runs: JudgedRun[]; questions?: ResearchQuestion[] | null; result?: Partial<RunResult>; job?: JobSummary; comparison?: RunComparison; path?: string }

function open({ runs, questions = REGISTER.questions, result, job, comparison, path = "/runs" }: Scenario): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const data = url.includes("/register") ? { ...REGISTER, questions } : url.includes("/strategies/runs/compare") ? comparison
      : url.includes("/strategies/runs/") ? { ...runs.find((run) => url.includes(run.runId)), job: job ?? JOB, result: { ...RESULT, ...result } }
        : runs;
    return new Response(JSON.stringify({ status: "ready", data, issues: [] }), { headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("EventSource", class { close(): void {} addEventListener(): void {} });
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[path]}><ResearchRunsPage /></MemoryRouter>
    </QueryClientProvider>,
  );
  return fetchMock;
}

test("without runs it names the next step", async () => {
  open({ runs: [] });
  expect(await screen.findByText("还没有运行")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: /打开策略实验室/ })).toBeInTheDocument();
});

test("a withdrawn run is hidden until asked for, then unmistakable", async () => {
  open({ runs: [WITHDRAWN_RUN] });
  expect(await screen.findByText("现有 1 次运行全部作废，只能用于审计。")).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "显示作废 1" }));
  expect(await screen.findByRole("note")).toHaveTextContent("作废，数字不能引用。在执行时钟修复之前生成，成交时点有误。当时的裁决也是未通过。保留它只为审计。");
  const measured = await screen.findByRole("region", { name: "实测结果" });
  expect(measured).toHaveAttribute("data-withdrawn", "true");
  expect(within(measured).getByRole("heading")).toHaveTextContent("实测结果（作废）");
});

test("a failed check is a conclusion, shown with what was measured and required", async () => {
  open({ runs: [RUN] });
  const checks = await screen.findByRole("region", { name: "验收检查" });
  expect(checks).toHaveTextContent("1 / 2 通过");
  const row = (name: string): HTMLElement => within(checks).getByRole("row", { name: new RegExp(name) });
  expect(row("最大单一因子占比")).toHaveTextContent("未通过71.54%不超过 60%");
  // The producer marks a gate it never asked for as passed; the page must not.
  expect(row("基准对照")).toHaveTextContent("未评估没有要求");
  expect(row("基准对照")).not.toHaveTextContent("通过");
  expect(screen.getByText("只有 160 个评估交易日，不到一年，年化数字不稳定。")).toBeInTheDocument();
});

test("a crash shows its diagnosis, the next step and a retry", async () => {
  const job: JobSummary = {
    ...JOB, status: "failed", canRetry: true, exitStatusObserved: false,
    failure: { code: "out_of_memory", title: "进程内存或显存耗尽", detail: "CUDA out of memory", remediation: "缩小研究范围后重试。", retryable: true, logTail: ["line one"], exitCode: null },
  };
  const fetchMock = open({ runs: [{ ...RUN, job, standing: "unverified" }], job, result: { acceptance: null, governance: null, training: null, backtest: null, candidates: [] } });
  expect(await screen.findByRole("heading", { name: "进程内存或显存耗尽" })).toBeInTheDocument();
  expect(screen.getByText("缩小研究范围后重试。")).toBeInTheDocument();
  expect(screen.getByText(/不能断定它是完成还是中断/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "重试" }));
  await waitFor(() => expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith("/jobs/job_1/retry"))).toBe(true));
});

test("a running job adopted after a restart shows progress, not a failure", async () => {
  const job: JobSummary = {
    ...JOB, status: "running", terminal: false, adopted: true, progress: 0.48, lastOutputAt: new Date(Date.now() - 3_600_000).toISOString(),
    stages: [{ id: "training", label: "滚动样本外训练", startedAt: RUN.createdAt, status: "running" }],
  };
  open({ runs: [{ ...RUN, job, standing: "unverified" }], job });
  const progress = await screen.findByRole("region", { name: "进度" });
  expect(progress).toHaveTextContent("48%");
  expect(progress).toHaveTextContent("滚动样本外训练");
  expect(progress).toHaveTextContent("很久没有输出");
  expect(progress).toHaveTextContent("服务重启后重新接管了这个任务");
  expect(screen.getByRole("button", { name: "停止" })).toBeEnabled();
});

test("comparison takes at most four runs and names no winner across windows", async () => {
  const runs = ["a", "b", "c", "d", "e"].map((id) => ({ ...RUN, runId: `run_${id}`, strategyName: `策略 ${id}` }));
  const comparison: RunComparison = {
    runs: runs.slice(0, 2), gates: [], differences: ["评估区间"],
    metrics: [{ key: "governance.pbo", label: "过拟合概率（PBO）", group: "过拟合检验", direction: "lower", unit: "number", values: [0.05, null], bestIndex: null }],
  };
  open({ runs, comparison });
  for (const id of ["a", "b", "c", "d"]) fireEvent.click(await screen.findByRole("checkbox", { name: new RegExp(`策略 ${id}`) }));
  expect(screen.getByRole("checkbox", { name: /策略 e/ })).toBeDisabled();
  const table = await screen.findByRole("region", { name: "运行对比" });
  expect(table).toHaveTextContent("评估区间不同，数字不能直接比较");
  // A run that never measured something shows a gap, not a zero.
  expect(within(table).getByRole("row", { name: /PBO/ })).toHaveTextContent("0.050没有产出");
});

test("a link that names a missing run says so instead of silently showing another", async () => {
  open({ runs: [RUN], path: "/runs?run=run_gone" });
  const notice = await screen.findByText(/链接指定的运行 run_gone 不存在。下面是 多因子周频。/);
  expect(document.getElementById("chosen")).toContainElement(notice); // where a link leads
  cleanup();
  // With nothing usable to fall back on, the dead link is still the first thing to know.
  open({ runs: [WITHDRAWN_RUN], path: "/runs?run=run_gone" });
  expect(await screen.findByText(/链接指定的运行 run_gone 不存在。/)).toBeInTheDocument();
  expect(screen.getByText("没有可用的运行")).toBeInTheDocument();
});

test("every registered question is listed with its answer, the open ones as open", async () => {
  open({ runs: [] });
  const rows = within(await screen.findByRole("table", { name: "研究问题" })).getAllByRole("row").slice(1);
  expect(rows[0]).toHaveTextContent("每周选 50 只能不能跑赢等权？ 收益 E1未通过，无法判定数据分不清。docs/research/preregistrations/E1.md");
  expect(within(rows[0]).getByRole("link", { name: "每周选 50 只能不能跑赢等权？" })).toHaveAttribute("href", "/backtests?run=bt_e1");
  expect(rows.slice(0, 2).map((row) => row.querySelector("[id]")?.id)).toEqual(["E1", "FUND"]); // where a link from the sources of the data arrives
  expect(within(rows[1]).queryByRole("link")).toBeNull(); // nothing was run
  expect(rows[1]).toHaveTextContent("准备中还没有结果");
  expect(screen.queryByText("不用你做什么，结果出来后会写在这里。")).toBeNull();
});

test("a study that is running says that the reader has nothing to do", async () => {
  open({ runs: [], questions: [{ ...REGISTER.questions![0], status: "running", expected: "2099-12-27", result: "12 月 26 日开始。" }, REGISTER.questions![1]] });
  const rows = within(await screen.findByRole("table", { name: "研究问题" })).getAllByRole("row").slice(1);
  expect(rows[0]).toHaveTextContent("进行中预计 2099-12-27 有结论12 月 26 日开始。不用你做什么，结果出来后会写在这里。");
  expect(rows[1]).not.toHaveTextContent("不用你做什么");
});
