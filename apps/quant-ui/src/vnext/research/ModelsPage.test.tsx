import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, expect, test, vi } from "vitest";
import type { BacktestSummary, ModelDetail } from "../../api/types";
import { backtest } from "../../test/backtest";
import { model } from "../../test/model";
import { ModelsPage } from "./ModelsPage";

vi.mock("../../components/EChart", () => ({ EChart: ({ ariaLabel }: { ariaLabel?: string }) => <div role="img" aria-label={ariaLabel} /> }));

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const withdrawn = model({
  id: "old", name: "v88_rl_overlay", modelType: "ppo_policy", standing: "withdrawn", standingReasons: ["评估窗口与隔离窗重叠"],
  metrics: [{ key: "strict_annualized", label: "年化收益", value: 1.9651, unit: "ratio" }], runPath: "runtime/models/v88_rl_overlay",
});

function open(models: ModelDetail[], search = "", backtests: BacktestSummary[] = [], runs: string[] = [], result: unknown = null): void {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const { pathname } = new URL(String(input));
    const id = /\/models\/(.+)$/.exec(pathname)?.[1];
    if (pathname.endsWith("/register")) return new Response(JSON.stringify({ status: "ready", data: { questions: [{ id: "ALPHA_C37", status: "running", expected: "2027-01-02" }] }, issues: [] }), { headers: { "Content-Type": "application/json" } });
    if (pathname.endsWith("/factors/model-result")) return new Response(JSON.stringify({ status: "ready", data: result, issues: [] }), { headers: { "Content-Type": "application/json" } });
    const data = id ? models.find((item) => item.id === id) : pathname.endsWith("/backtests") ? backtests
      : pathname.endsWith("/strategies/runs") ? runs.map((runId) => ({ runId })) : models;
    return new Response(JSON.stringify({ status: "ready", data, issues: [] }), { headers: { "Content-Type": "application/json" } });
  }));
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[`/models${search}`]}><ModelsPage /></MemoryRouter>
    </QueryClientProvider>,
  );
}

test("says plainly that no model may be used, and keeps withdrawn numbers off the page", async () => {
  open([withdrawn, model()]);
  expect(await screen.findByText(/现在不能用任何模型做决策/)).toHaveTextContent("共 2 个：1 个作废，0 个未通过，1 个未裁决");
  const table = screen.getByRole("table", { name: "模型列表" });
  expect(within(table).getByRole("button", { pressed: true })).toHaveTextContent("Ridge 回归");
  expect(within(table).queryByText("v88_rl_overlay")).toBeNull();
  expect(await screen.findByText("0.031")).toBeInTheDocument();
  expect(screen.queryByText("196.51%")).toBeNull();
});

test("a model is called by its kind, its code comes second, and the page says why results are void", async () => {
  open([withdrawn, { ...withdrawn, id: "older", standingReasons: ["评估窗口与隔离窗重叠", "成交时点有误"] }, model({ sampleCount: null })]);
  const table = await screen.findByRole("table", { name: "模型列表" });
  const name = within(table).getByRole("rowheader");
  expect(within(name).getByRole("button")).toHaveTextContent(/^Ridge 回归$/);
  expect(name).toHaveTextContent("v9/ridge");
  const reasons = within(screen.getByRole("table", { name: "作废的原因" })).getAllByRole("row").slice(1);
  expect(reasons.map((row) => row.textContent)).toEqual(["评估窗口与隔离窗重叠2", "成交时点有误1"]);
  expect(screen.getByText("共 2 个作废，一个可以有几条原因")).toBeInTheDocument();
});

test("a policy is trained in steps, not on samples", async () => {
  open([model({ modelType: "ppo_policy", sampleCount: 1000 })]);
  expect(within(await screen.findByRole("table", { name: "模型列表" })).getByText("1,000 步")).toBeInTheDocument();
});

test("a linked withdrawn model is marked before its numbers", async () => {
  open([withdrawn, model()], "?modelId=old");
  expect(await screen.findByRole("note")).toHaveTextContent("作废，数字不能引用。评估窗口与隔离窗重叠");
  expect(await screen.findByRole("heading", { name: "评估指标（作废）" })).toBeInTheDocument();
  expect((await screen.findByText("196.51%")).closest("[data-withdrawn='true']")).not.toBeNull();
});

test("no evaluation is stated, not shown as an empty chart", async () => {
  open([model({ metrics: [], trainingCurve: [] })]);
  expect(await screen.findByText("没有评估记录")).toBeInTheDocument();
  expect(screen.queryByRole("img")).toBeNull();
});

test("shows the training curve and links to the model's own backtest and run", async () => {
  const run = "runtime/reports/strategy_studio/a/runs/run_abc123";
  open([model({ trainingCurve: [{ epoch: 0, loss: 0.3, validationLoss: 0.2 }] })], "", [backtest("bt", { path: `${run}/backtest` })], ["run_abc123"]);
  expect(await screen.findByRole("img", { name: "训练损失与验证损失随轮次变化" })).toBeInTheDocument();
  expect(await screen.findByRole("link", { name: "打开它的回测" })).toHaveAttribute("href", "/backtests?run=bt");
  expect(await screen.findByRole("link", { name: "打开训练它的运行" })).toHaveAttribute("href", "/runs?run=run_abc123#chosen");
});

test("a run whose strategy is archived has no page, so its model links to none", async () => {
  open([model({ runPath: "runtime/reports/strategy_studio/a/runs/run_abc123" })], "", [], ["run_other"]);
  expect(await screen.findByText("0.031")).toBeInTheDocument();
  expect(screen.queryByRole("link", { name: "打开训练它的运行" })).toBeNull();
});

test("withdrawn models are listed only on request and never become the subject", async () => {
  open([withdrawn, model()]);
  fireEvent.click(await screen.findByRole("button", { name: "显示作废 1" }));
  const table = screen.getByRole("table", { name: "模型列表" });
  expect(within(table).getByText("v88_rl_overlay")).toBeInTheDocument();
  expect(within(table).getByRole("button", { pressed: true })).toHaveTextContent("Ridge 回归");
});

test("the hybrid is said here in the words of the start page, with when its verdict is due", async () => {
  open([model()]);
  expect(await screen.findByText("检验正在运行，预计 2027-01-02 出结论。")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "看输入与结果" })).toHaveAttribute("href", "/factors?view=model");
});

test("a published result without its correction is not quoted bare here either", async () => {
  open([model()], "", [], [], { state: "published", conditions: [{ id: "growth_10_above", passed: false }], excess: { point: 3, low: -1, high: 7 }, model: { fall: 0.3 }, start: "2019-01-03", end: "2025-08-28", priceSteps: null });
  expect(await screen.findByText("股价调整的更正还没有算，这个结论先不要单独引用。")).toBeInTheDocument();
});
