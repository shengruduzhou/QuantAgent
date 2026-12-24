import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, test, vi } from "vitest";
import type { JobSummary } from "../../api/types";
import { cleanHealthcheck, healthyPipeline, operationsHealth } from "../../test/operationsHealth";
import { REGISTER } from "../../test/register";
import { recentFailures } from "../../domain/jobs";
import { VNextDashboard } from "./VNextDashboard";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const withdrawn = { standing: "withdrawn", standingReasons: ["在执行时钟修复之前生成"] };

function serve(routes: Record<string, unknown>): QueryClient {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const path = Object.keys(routes).find((route) => String(input).includes(route));
    const data = path ? routes[path] : [];
    return data === "down"
      ? new Response(JSON.stringify({ detail: "Quant API unavailable" }), { status: 503, headers: { "Content-Type": "application/json" } })
      : new Response(JSON.stringify({ status: "ready", data, issues: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><MemoryRouter><VNextDashboard /></MemoryRouter></QueryClientProvider>);
  return client;
}

const pipelineRegion = (): Promise<HTMLElement> => screen.findByRole("region", { name: /^每日流水线\s*(失败|状态未知|部分完成|正常)/ });

describe("landing page", () => {
  test("a failing pipeline states what failed, since when, how often and what to do", async () => {
    serve({ "/operations/health": operationsHealth() });
    const region = await pipelineRegion();
    expect(region).toHaveTextContent("失败目标委托、模拟成交未完成");
    expect(region).toHaveTextContent("不用做什么。下一次自动更新会再试。"); // the reader's own part comes first
    expect(within(region).getByText("原因、步骤和健康检查").closest("details")).not.toHaveAttribute("open");
    expect(region).toHaveTextContent("自 2026-08-10 起连续 97 次运行没有全部完成，最后一次全部完成是 2026-08-07");
    expect(region).toHaveTextContent("自 2026-11-26，19 次运行");
    expect(within(region).getByText("600000.SH")).toBeInTheDocument();
    expect(within(region).getByText("补齐这些股票的 K 线。")).toBeInTheDocument();
    expect(within(region).getByRole("link", { name: /打开数据与产物/ })).toHaveAttribute("href", "/runtime?view=data");
    expect(region).toHaveTextContent("runtime/paper/fresh_blind/daily/2026-12-22_health.json");
  });

  test("an error nobody has classified yet is shown as it was written", async () => {
    const cause = { code: "unclassified", stage: "data", summary: "原因没有归类，请看下面的原始错误。", detail: "KeyError: 'close'", since: "2026-12-22", runs: 1, blocking: [], todo: "把原始错误交给工程处理。" };
    serve({ "/operations/health": operationsHealth({ cause }) });
    expect(within(await pipelineRegion()).getByText("KeyError: 'close'")).toBeInTheDocument();
  });

  test("other healthcheck findings are listed with their age, and a missing record is not silence", async () => {
    serve({ "/operations/health": operationsHealth() });
    const region = await pipelineRegion();
    expect(region).toHaveTextContent("行情完整性未通过，2026-12-20 起记录，3 天");
    expect(within(region).getByText("6 只股票停止更新")).toHaveAttribute("title", "PANEL_SYMBOLS_STOPPED_WITHOUT_EVIDENCE 6");
    cleanup();
    serve({ "/operations/health": operationsHealth({ healthcheck: { ...cleanHealthcheck, status: "unknown", reason: "健康检查没有写出记录", generatedAt: null } }) });
    expect(await pipelineRegion()).toHaveTextContent("健康检查状态未知健康检查没有写出记录。没有这份记录，运行完成也不算正常。");
  });

  test("an unreachable health endpoint is unknown, never healthy", async () => {
    serve({ "/operations/health": "down" });
    const region = await pipelineRegion();
    expect(region).toHaveTextContent("状态未知");
    expect(within(region).getByRole("alert")).toHaveTextContent("不要当作正常处理");
    expect(region).not.toHaveTextContent("正常。");
  });

  test("a failed refresh replaces the last healthy answer with unknown", async () => {
    const client = serve({ "/operations/health": operationsHealth(healthyPipeline) });
    expect(await pipelineRegion()).toHaveTextContent("正常");
    vi.stubGlobal("fetch", vi.fn(async () => new Response("{}", { status: 503 })));
    await client.refetchQueries({ queryKey: ["operations-health"] }).catch(() => undefined);
    await waitFor(() => expect(screen.getByRole("region", { name: /每日流水线.*状态未知/ })).toBeInTheDocument());
  });

  test("partial fills are not presented as a healthy run", async () => {
    serve({ "/operations/health": operationsHealth({ status: "degraded", reason: "部分候选没有下单" }) });
    const region = await pipelineRegion();
    expect(region).toHaveTextContent("部分完成");
    expect(region).not.toHaveTextContent("正常");
  });

  test("stale data and hard deadlines come with their dates", async () => {
    serve({ "/operations/health": operationsHealth() });
    const rows = within(await screen.findByRole("region", { name: "数据新鲜度" })).getAllByRole("row");
    expect(rows[1]).toHaveTextContent("证券主表");
    expect(rows[1]).toHaveTextContent("2026-07-26");
    expect(rows[1]).toHaveTextContent("过期");
    expect(rows[2]).toHaveTextContent("最新还差最近 1 个交易日，属于正常节奏"); // "current" with a day missing says so
    const deadline = screen.getByRole("region", { name: "硬性截止日" });
    expect(deadline).toHaveTextContent("2026-12-31");
    expect(deadline).toHaveTextContent("还剩 7 个交易日");
  });

  test("what waits for the owner is on the first page, and an unreadable list is not an empty one", async () => {
    serve({ "/register": REGISTER });
    const waiting = await screen.findByText("是否每晚自动抓收盘快照？");
    const region = screen.getByRole("region", { name: "等你决定" });
    expect(region).toContainElement(waiting);
    expect(region).toHaveTextContent("1 项，在和 Claude 的对话里答复");
    expect(region).not.toHaveTextContent("是否启用备用名单？"); // answered already
    expect(screen.getByRole("region", { name: "研究结论" })).toHaveTextContent("目标每年比等权组合多赚至少 10 个百分点。");
    cleanup();
    serve({ "/register": { ...REGISTER, decisions: { open: [], answered: [] } } });
    expect(await screen.findByText("目前没有等你决定的事。")).toBeInTheDocument();
    for (const answer of [{ ...REGISTER, decisions: null }, "down"]) {
      cleanup();
      serve({ "/register": answer });
      expect(await screen.findByText("读不到待决事项。这不代表没有。")).toBeInTheDocument();
    }
  });

  test.each([
    [[{ text: "窗口不完整", raw: "x" }, { text: "S4 还没有重放", raw: "y" }], "还不能揭盲，差 2 个条件。"],
    [[], "文件能证明的条件都已满足，等待人工裁决。"],
    [null, "不知道还差哪些条件才能揭盲。"],
  ])("the blinded test says how far it is from its first read: %#", async (refusals, shown) => {
    serve({ "/governance/status": { blindTest: { status: "ready", firstRead: { refusals } } } });
    expect(await screen.findByText(shown)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "查看条件" })).toHaveAttribute("href", "/governance");
  });

  test("an unreadable blinded test is unknown", async () => {
    serve({ "/governance/status": { blindTest: { status: "unknown", reason: "登记缺失", sourcePath: "x" } } });
    expect(await screen.findByText("不知道还差哪些条件才能揭盲。")).toBeInTheDocument();
  });

  test("withdrawn backtests are counted, never quoted", async () => {
    serve({
      "/operations/health": operationsHealth(),
      "/backtests": [
        { id: "a", name: "retrain", totalReturn: 0.3652, ...withdrawn },
        { id: "b", standing: "failed", standingReasons: ["研究裁决为未通过"], preregistration: { experiment: "E1", verdict: "FAIL", inconclusive: true, criteria: [{ id: "years", label: "四年为正", passed: false, measured: null }, { id: "excess", label: "超额下限高于 0", passed: false, measured: "超额年化 +1.00 个百分点，95% 区间 -10.00 到 +10.00" }], sourcePath: "runtime/research/e1/verdict.json" } },
      ],
      "/models": [{ id: "m", ...withdrawn }],
    });
    const region = await screen.findByRole("region", { name: "研究结论" });
    await waitFor(() => expect(region).toHaveTextContent("没有策略通过预先登记的检验"));
    expect(region).toHaveTextContent("E1未通过，数据无法判定有没有超额。超额年化 +1.00 个百分点，95% 区间 -10.00 到 +10.00。");
    expect(within(region).getByRole("row", { name: /回测 0 0 1 1/ })).toBeInTheDocument();
    expect(document.body).not.toHaveTextContent("36.52");
  });
});

test("only failures of the last week count as this morning's work", () => {
  const now = Date.parse("2026-12-22T12:00:00Z");
  const job = (finishedAt: string, status = "failed"): JobSummary => ({ id: finishedAt, status, createdAt: finishedAt, finishedAt } as JobSummary);
  expect(recentFailures([job("2026-12-21T00:00:00Z"), job("2026-07-31T00:00:00Z"), job("2026-12-21T01:00:00Z", "rejected")], now).map((item) => item.id)).toEqual(["2026-12-21T00:00:00Z"]);
});
