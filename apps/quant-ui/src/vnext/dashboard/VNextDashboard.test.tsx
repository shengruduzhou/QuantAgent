import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, test, vi } from "vitest";
import type { JobSummary } from "../../api/types";
import { cleanHealthcheck, healthyPipeline, operationsHealth } from "../../test/operationsHealth";
import { paperAccount } from "../../test/paperAccount";
import { REGISTER } from "../../test/register";
import { jobLine, recentFailures } from "../../domain/jobs";
import { VNextDashboard } from "./VNextDashboard";

afterEach(() => {
  cleanup();
  localStorage.clear();
  vi.unstubAllGlobals();
});

const withdrawn = { standing: "withdrawn", standingReasons: ["在执行时钟修复之前生成"] };

function serve(routes: Record<string, unknown>, address = "/"): QueryClient {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const path = Object.keys(routes).find((route) => String(input).includes(route));
    const data = path ? routes[path] : String(input).includes("/paper/account") ? paperAccount() : [];
    return data === "down"
      ? new Response(JSON.stringify({ detail: "Quant API unavailable" }), { status: 503, headers: { "Content-Type": "application/json" } })
      : new Response(JSON.stringify({ status: "ready", data, issues: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
  }));
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(<QueryClientProvider client={client}><MemoryRouter initialEntries={[address]}><VNextDashboard /></MemoryRouter></QueryClientProvider>);
  return client;
}

const pipelineRegion = (): Promise<HTMLElement> => screen.findByRole("region", { name: /^每日流水线\s*(失败|状态未知|部分完成|正常)/ });

describe("landing page", () => {
  test("a failing pipeline states what failed, since when, how often and what to do", async () => {
    serve({ "/operations/health": operationsHealth() });
    const region = await pipelineRegion();
    expect(region).toHaveTextContent("失败2026-12-22 的运行有 2 步没有完成：目标委托、模拟成交");
    expect(region).toHaveTextContent("不用做什么。下一次自动更新会再试。"); // the reader's own part comes first
    expect(within(region).getByText("原因、步骤和健康检查").closest("details")).not.toHaveAttribute("open");
    expect(region).toHaveTextContent("从 2026-08-10 起 91 个交易日没有一次全部完成。 最后一次全部完成是 2026-08-07");
    expect(region).toHaveTextContent("当前原因从 2026-11-26 起有记录，共 19 个交易日");
    expect(within(region).getByText("600000.SH")).toBeInTheDocument();
    expect(within(region).getByText("补齐这些股票的 K 线。")).toBeInTheDocument();
    expect(within(region).getByRole("link", { name: /打开数据与产物/ })).toHaveAttribute("href", "/runtime?view=data");
    expect(region).toHaveTextContent("runtime/paper/fresh_blind/daily/2026-12-22_health.json");
  });

  test("an error nobody has classified yet is shown as it was written", async () => {
    const cause = { code: "unclassified", stage: "data", summary: "原因没有归类，请看下面的原始错误。", detail: "KeyError: 'close'", since: "2026-12-22", sessions: 1, blocking: [], todo: "把原始错误交给工程处理。", action: "查看当日日志。", path: null };
    serve({ "/operations/health": operationsHealth({ cause }) });
    expect(within(await pipelineRegion()).getByText("KeyError: 'close'")).toBeInTheDocument();
  });

  test("a run that finished with a failed check says so in one sentence, with the numbers and what to do", async () => {
    // "The latest run completed" stood beside "Failed", and the reasons were two folds deep
    serve({ "/operations/health": operationsHealth({ outage: null, cause: null, reason: "运行跑完了，但 1 项检查失败：行情完整性", todo: "你不用做什么：选股照常进行。" }),
      "/operations/schedule": [["price_update", "2099-12-28T05:00+08:00"], ["blind_test", "2099-12-25T15:30+08:00"], ["concepts", "2099-12-25T16:30+08:00"]].map(([id, nextRunAt]) => ({ id, title: id, purpose: "", at: "05:00", state: "ran", lastRunAt: null, nextRunAt, tracePath: "x" })) });
    const region = await pipelineRegion();
    const header = within(region.querySelector("header") as HTMLElement);
    expect(header.getByRole("heading", { level: 2 })).toHaveTextContent("失败运行跑完了，但 1 项检查失败：行情完整性");
    expect(within(header.getByRole("list", { name: "没有通过的原因" })).getByText("6 只股票停止更新")).toHaveAttribute("title", "PANEL_SYMBOLS_STOPPED_WITHOUT_EVIDENCE 6");
    expect(header.getByRole("link", { name: "看是哪几只股票、缺哪几天" })).toHaveAttribute("href", "/runtime?view=data&dataset=market_panel#missing-stocks");
    expect(await within(region).findByText("接下来自动运行：12-25 15:30 打分记账，12-28 05:00 行情补数（北京时间）。")).toBeInTheDocument();
    expect(region.querySelector(".ops-todo")).toHaveTextContent(/^你不用做什么：选股照常进行。最近一次运行是 2026-12-22，15:30 记录。/);
    expect(region).not.toHaveTextContent("已完成");
  });

  test("other healthcheck findings are listed with their age, and a missing record is not silence", async () => {
    serve({ "/operations/health": operationsHealth() });
    const region = await pipelineRegion();
    expect(within(region).getByRole("heading", { level: 4 })).toHaveTextContent("行情完整性 从 2026-12-18 起有记录，共 3 个交易日");
    expect(within(region).getByText("6 只股票停止更新")).toHaveAttribute("title", "PANEL_SYMBOLS_STOPPED_WITHOUT_EVIDENCE 6");
    // "all results" are all of them; the one that repeats the stages is named, and not counted
    expect(region).toHaveTextContent("健康检查2026-12-22 17:30，共 3 项检查：1 项失败，2 项通过");
    expect(region).toHaveTextContent("“当日各步骤”也没有通过。说的是上面已经写出的问题，不另算一项。2 项通过：账本哈希链、当日是否运行。");
    cleanup();
    serve({ "/operations/health": operationsHealth({ ...healthyPipeline, healthcheck: { ...cleanHealthcheck, checks: 3, passed: ["账本哈希链"], runAgainSince: ["当日各步骤", "候选 S1 下单与成交"] } }) });
    const overtaken = await pipelineRegion();
    expect(overtaken).toHaveTextContent("共 3 项检查：2 项等下次检查，1 项通过");
    expect(overtaken).toHaveTextContent("2 项在上次检查时没有通过，之后又运行过，等下次检查再下结论：当日各步骤、候选 S1 下单与成交。1 项通过：账本哈希链。");
    expect(overtaken).not.toHaveTextContent("见上面各阶段");
    cleanup();
    serve({ "/operations/health": operationsHealth({ healthcheck: { ...cleanHealthcheck, status: "unknown", reason: "健康检查没有写出记录", generatedAt: null } }) });
    const unknown = await pipelineRegion();
    expect(unknown).toHaveTextContent("健康检查没有写出记录。没有这份记录，运行完成也不算正常。");
    expect(unknown).not.toHaveTextContent("项通过"); // what passed before says nothing about today
  });

  test("a reminder beside a failed check is named with what it asks of the reader: nothing", async () => {
    const failed = operationsHealth().pipeline.healthcheck.findings[0];
    const reminder = { ...failed, id: "exchange_evidence", label: "交易所停复牌与退市登记", state: "warning" as const, todo: "不用你处理：每个工作日早上自动重读。", details: [{ text: "深市停复牌登记读取超时", raw: "x" }] };
    const healthcheck = { ...cleanHealthcheck, status: "failed" as const, checks: 12, passed: Array.from({ length: 10 }, (_, at) => `检查 ${at}`), statedAbove: ["当日各步骤"], findings: [failed, reminder] };
    serve({ "/operations/health": operationsHealth({ outage: null, cause: null, reason: "运行跑完了，但 1 项检查失败：行情完整性；1 项提醒：交易所停复牌与退市登记", todo: failed.todo, healthcheck }) });
    const region = await pipelineRegion();
    expect(region.querySelector(".ops-todo")).toHaveTextContent("你不用做什么：选股照常进行。提醒：交易所停复牌与退市登记。不用你处理：每个工作日早上自动重读。");
    expect(within(region).getByRole("list", { name: "没有通过的原因" })).not.toHaveTextContent("深市"); // the reasons are those of the failure
    expect(region).toHaveTextContent("共 12 项检查：1 项失败，1 项提醒，10 项通过");
    cleanup();
    serve({ "/operations/health": operationsHealth({ ...healthyPipeline, status: "degraded", reason: "运行跑完了，有 1 项提醒：交易所停复牌与退市登记", todo: reminder.todo, healthcheck: { ...healthcheck, status: "warning", findings: [reminder] } }) });
    expect((await pipelineRegion()).querySelector(".ops-todo")).toHaveTextContent(/^不用你处理：每个工作日早上自动重读。最近一次/); // said once
  });

  test("a check that failed carries the sign of a failure among the steps, not that of a warning", async () => {
    const stages = [{ id: "data", label: "行情数据", state: "ok" as const, raw: "OK" }, { id: "panel", label: "行情完整性", state: "incomplete" as const, raw: "INCOMPLETE" }];
    serve({ "/operations/health": operationsHealth({ outage: null, cause: null, latestRun: { runDate: "2026-12-25", recordedAt: null, completed: true, stages } }) });
    const [fine, failed] = within(within(await pipelineRegion()).getByRole("list", { name: "2026-12-25 运行的各阶段" })).getAllByRole("listitem");
    expect([fine, failed].map((step) => [step.dataset.tone, step.textContent])).toEqual([["success", "行情数据完成"], ["danger", "行情完整性检查失败"]]);
  });

  test("an unreachable health endpoint is unknown, never healthy", async () => {
    serve({ "/operations/health": "down" });
    const region = await pipelineRegion();
    expect(region).toHaveTextContent("状态未知");
    expect(within(region).getByRole("alert")).toHaveTextContent("不要当作正常处理");
    expect(region).not.toHaveTextContent("正常。");
  });

  test("a recent job opens its run, under the name of the run and with the time it was started", async () => {
    // Five rows named "策略全流程" that did nothing when pressed, each a minute later than in the drawer of jobs.
    const run = (id: string, over: Partial<JobSummary> = {}): JobSummary => ({
      id, runId: `run_${id}`, type: "strategy-pipeline", status: "succeeded", commandId: "run-full-real-training-v7", createdAt: "2026-08-01T03:38:57+00:00", finishedAt: "2026-08-01T03:39:39+00:00",
      elapsedSeconds: 41, outputPaths: [], labels: { strategyName: "候选对照 · 短周期" }, ...over,
    });
    const jobs = [run("a"), run("b", { runId: null, labels: { strategyName: "端到端旅程" } }), run("c", { status: "failed", labels: {}, createdAt: "2026-07-31T21:52:54+00:00", failure: { code: "x", title: "可选的股票太少", detail: "", remediation: "", retryable: false, logTail: [] } })];
    serve({ "/jobs": jobs });
    const panel = within(await screen.findByRole("region", { name: "最近的任务" }));
    const [first, second, third] = (await panel.findAllByRole("listitem"));
    expect(within(first).getByRole("link")).toHaveAttribute("href", "/runs?run=run_a#chosen");
    expect(first).toHaveTextContent("候选对照 · 短周期2026-08-01 11:38 · 用时 41 秒完成");
    expect(first).toHaveTextContent(jobLine(jobs[0])); // the line that the drawer shows
    expect(within(second).queryByRole("link")).toBeNull();
    expect(second).toHaveTextContent("端到端旅程2026-08-01 11:38 · 用时 41 秒没有可以打开的页面，日志在底部的“任务”里完成");
    expect(third).toHaveTextContent("策略全流程2026-08-01 05:52 · 可选的股票太少 · 用时 41 秒失败");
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
    expect(rows[2]).toHaveTextContent("还差最近 1 个交易日，属于正常节奏"); // "current" with a day missing says so
    expect(rows[2]).toHaveTextContent(/最新1 项检查失败$/); // up to date is not the same as complete
    const deadline = screen.getByRole("region", { name: "硬性截止日" });
    expect(deadline).toHaveTextContent("2026-12-31");
    expect(deadline).toHaveTextContent(/ 还剩 7 个交易日/); // the state before it is a word of its own
  });

  test("what waits for the owner is on the first page, and an unreadable list is not an empty one", async () => {
    const [question, ...others] = REGISTER.decisions!.open;
    serve({ "/register": { ...REGISTER, decisions: { ...REGISTER.decisions, open: [{ ...question, files: ["runtime/data/old_a.parquet", "runtime/data/old_b.parquet"] }, ...others] } } });
    const waiting = await screen.findByText("是否每晚自动抓收盘快照？");
    expect(screen.getByText("2 个文件").closest("details")).toHaveTextContent("runtime/data/old_a.parquetruntime/data/old_b.parquet"); // the answer is about these and no others
    const region = screen.getByRole("region", { name: "等你决定" });
    expect(region).toContainElement(waiting);
    expect(region).toHaveTextContent("1 项。点一个答复就会复制，粘贴到和 Claude 的对话里");
    expect(region).not.toHaveTextContent("是否启用备用名单？"); // answered already
    expect(screen.getByRole("region", { name: "研究结论" })).toHaveTextContent("目标 每年比等权组合多赚至少 10 个百分点。");
    cleanup();
    serve({ "/register": { ...REGISTER, decisions: { open: [], answered: [] } } });
    expect(await screen.findByText("目前没有等你决定的事。")).toBeInTheDocument();
    for (const answer of [{ ...REGISTER, decisions: null }, "down"]) {
      cleanup();
      serve({ "/register": answer });
      expect(await screen.findByText("读不到待决事项。这不代表没有。")).toBeInTheDocument();
    }
  });

  test.each([["9999-12-30", "最迟 9999-12-30 答复", "warning"], ["2026-01-05", "期限 2026-01-05 已过", "danger"]])("a decision needed by %s says so beside the question and in the tile", async (neededBy, words, tone) => {
    const [question, ...others] = REGISTER.decisions!.open;
    serve({ "/register": { ...REGISTER, decisions: { ...REGISTER.decisions, open: [{ ...question, neededBy }, ...others] } } });
    await screen.findByText("是否每晚自动抓收盘快照？");
    expect(within(screen.getByRole("region", { name: "等你决定" })).getByText(words)).toHaveAttribute("data-tone", tone);
    const tile = screen.getByRole("link", { name: /^等你决定\s*1 项/ });
    expect(within(tile).getByText(words)).toHaveAttribute("data-tone", tone);
  });

  test("the tile that counts what waits for the owner leads to the questions, also when their panel was hidden", async () => {
    localStorage.setItem("quantagent.dashboard.v1", JSON.stringify({ hidden: ["decisions"] }));
    serve({ "/register": REGISTER });
    const tile = await screen.findByRole("link", { name: /^等你决定\s*1 项/ });
    expect(screen.queryByRole("region", { name: "等你决定" })).toBeNull();
    fireEvent.click(tile);
    expect(tile).toHaveAttribute("href", "/#decisions");
    expect(await screen.findByRole("region", { name: "等你决定" })).toHaveAttribute("id", "decisions");
  });

  test("a failed check that waits for the owner asks the question of the register, and leads to it; answered, it asks nothing", async () => {
    const broken = operationsHealth({ outage: null, cause: null });
    const [question] = REGISTER.decisions!.open;
    const asked = { ...REGISTER, decisions: { open: [{ ...question, id: "repair", question: "是否用上核对过的更正？", settles: "panel_integrity" }, question], answered: [] } };
    localStorage.setItem("quantagent.dashboard.v1", JSON.stringify({ hidden: ["decisions"] }));
    serve({ "/operations/health": broken, "/register": asked });
    const [link, again] = await screen.findAllByRole("link", { name: "是否用上核对过的更正？" });
    expect(link.closest("p")).toHaveTextContent("这一项等你答复：是否用上核对过的更正？");
    expect(link).toHaveAttribute("href", "/#decision-repair");
    expect(again.closest(".ops-findings")).not.toBeNull(); // the list of all results says it as well
    fireEvent.click(link);
    expect((await screen.findByRole("region", { name: "等你决定" })).querySelector("#decision-repair")).toHaveTextContent("是否用上核对过的更正？");
    cleanup();
    localStorage.setItem("quantagent.dashboard.v1", JSON.stringify({ hidden: ["decisions"] }));
    serve({ "/operations/health": broken, "/register": asked }, "/#decision-repair"); // from the data page
    expect(await screen.findByRole("region", { name: "等你决定" })).toBeInTheDocument();
    cleanup();
    localStorage.clear();
    serve({ "/operations/health": broken, "/register": { ...asked, decisions: { open: [question], answered: [{ ...asked.decisions.open[0], answered: "2026-12-27", answer: "同意" }] } } });
    await screen.findByText(question.question);
    expect(screen.queryByText(/这一项等你答复/)).toBeNull();
  });

  test("a stock's link to its industry opens the market panel, also when it was hidden", async () => {
    localStorage.setItem("quantagent.dashboard.v1", JSON.stringify({ hidden: ["market"] }));
    serve({});
    expect(await screen.findByRole("region", { name: "研究结论" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "市场" })).toBeNull();
    cleanup();
    serve({}, "/?industry=银行#industries");
    expect(await screen.findByRole("region", { name: "市场" })).toBeInTheDocument();
  });

  test.each([
    [["unmet", "unmet", "met"], "还不能揭盲：2 个条件没有满足。"],
    [["unmet", "unknown", "unknown"], "还不能揭盲：1 个条件没有满足，2 个不知道。"],
    [["met", "unknown"], "不知道能不能揭盲：1 个条件不知道。"],
    [["met", "met"], "文件能证明的条件都已满足。其余条件由人核对，揭盲之前先登记。"],
  ])("the blinded test says how far it is from its first read: %#", async (states, shown) => {
    const conditions = states.map((state, index) => ({ id: String(index), label: "x", state, value: null, raw: null }));
    serve({ "/governance/status": { blindTest: { status: "ready", recordedAt: "2026-12-24T18:45:02+09:00", laterRun: "2026-12-25", lastFailedDay: { date: "2026-12-24", reason: "行情落后 2 个交易日" }, firstRead: { conditions } } } });
    expect(await screen.findByText(shown)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "查看条件" })).toHaveAttribute("href", "/governance#first-read");
    const panel = screen.getByRole("region", { name: "盲测" });
    expect(panel).toHaveTextContent("盲测截至 12-24 17:45"); // the registry of the evening before is not today's state
    expect(panel).toHaveTextContent("2026-12-24 不算正常日，当时行情落后 2 个交易日。 2026-12-25 的运行在这之后，还没有登记。");
  });

  test("an unreadable blinded test is unknown", async () => {
    serve({ "/governance/status": { blindTest: { status: "unknown", reason: "登记缺失", sourcePath: "x" } } });
    expect(await screen.findByText("不知道能不能揭盲：读不到盲测记录。")).toBeInTheDocument();
  });

  test("withdrawn backtests are counted, never quoted", async () => {
    serve({
      "/operations/health": operationsHealth(),
      "/backtests": [
        { id: "a", name: "retrain", totalReturn: 0.3652, ...withdrawn },
        { id: "b", standing: "failed", standingReasons: ["没有达到预先登记的标准"] },
        { id: "c", isReference: true, standing: "control", standingReasons: ["实验的对照组合"] },
      ],
      "/models": [{ id: "m", ...withdrawn }],
    });
    const region = await screen.findByRole("region", { name: "研究结论" });
    expect(await within(region).findByRole("row", { name: "回测 不含 1 个对照组 0 0 1 1" })).toBeInTheDocument(); // the control is left out aloud
    expect(within(region).queryByRole("list")).toBeNull(); // no register, no counts of questions
    expect(region).not.toHaveTextContent("可以上线的策略"); // and nothing said about them
    expect(document.body).not.toHaveTextContent("36.52");
  });
});

test("a method that passed is not counted among the tests of return", async () => {
  const engineering = { ...REGISTER.questions![0], id: "ST", kind: "engineering", status: "passed" };
  serve({ "/register": { ...REGISTER, questions: [...REGISTER.questions!, engineering] } });
  const region = await screen.findByRole("region", { name: "研究结论" });
  expect(await within(region).findByRole("list", { name: "收益检验：能不能比等权组合多赚" })).toHaveTextContent("1准备中1未通过，无法判定");
  expect(within(region).getByRole("list", { name: "数据和工程检验：通过不代表赚钱" })).toHaveTextContent("1通过");
});

test("the measured excess says that it proves nothing, and leads to its backtest", async () => {
  const excess = { point: 2.26, low: -6.9, high: 10.63 };
  serve({ "/register": { ...REGISTER, questions: [{ ...REGISTER.questions![0], excess }, REGISTER.questions![1]] } });
  const tile = await screen.findByRole("link", { name: /比等权多（百分点\/年）/ });
  await waitFor(() => expect(tile).toHaveTextContent(/\+2\.26价量因子选股，回测：未通过，无法判定。95% 区间 −6\.90 至 \+10\.63。$/)); // short: the panel below says the rest
  expect(tile).toHaveAttribute("href", "/backtests?run=bt_e1");
  expect(screen.getByRole("link", { name: "打开这次回测" })).toHaveAttribute("href", "/backtests?run=bt_e1");
  const region = screen.getByRole("region", { name: "研究结论" });
  // The figure is the registered measure: the goal has no mark on it, and is said to be judged otherwise.
  expect(within(region).getByRole("figure")).toHaveAccessibleName("比等权组合每年多 +2.26 个百分点，95% 区间 −6.90 到 +10.63");
  expect(within(region).getByRole("figure")).not.toHaveTextContent("目标");
  expect(region).toHaveTextContent("目标里“每年多 10 个百分点”这一项，按两个年化收益之差判断，不看这个数。");
  expect(region).not.toHaveTextContent("这次的对照");
});

test("each answer says what it does, and a press copies it with its question", async () => {
  const writeText = vi.fn(async () => undefined);
  vi.stubGlobal("navigator", Object.assign(Object.create(navigator), { clipboard: { writeText } }));
  serve({ "/register": REGISTER });
  const region = within(await screen.findByRole("region", { name: "等你决定" }));
  expect(await region.findByText("每晚自动抓。")).toBeInTheDocument();
  expect(region.getByText("不答复").closest("div")).toHaveTextContent("不答复对话结束后就没有人抓。");
  expect(region.getByRole("button", { name: "同意设置" }).parentElement).toHaveTextContent("同意设置建议");
  fireEvent.click(region.getByRole("button", { name: "先不设" }));
  expect(await region.findByText("已复制“先不设”，粘贴到和 Claude 的对话里才算答复。")).toBeInTheDocument();
  expect(writeText).toHaveBeenCalledWith("关于“是否每晚自动抓收盘快照？”，我的决定是：先不设");
  writeText.mockRejectedValueOnce(new Error("denied"));
  fireEvent.click(region.getByRole("button", { name: "同意设置" }));
  expect(await region.findByText("浏览器不让复制。请在和 Claude 的对话里写明是哪个问题，以及“同意设置”。")).toBeInTheDocument();
});

test("what limits a passed test stands beside its number, and a running one says when its verdict is due", async () => {
  const [first, second] = REGISTER.questions!;
  serve({ "/register": { ...REGISTER, questions: [{ ...first, status: "running", expected: "2099-12-27" }, { ...second, status: "passed", result: "通过。", excess: { point: 4.52, low: 1.73, high: 7.31 }, limits: ["2021 年以来只有 2.2。", "没有过多重检验。"] }] } });
  const tile = await screen.findByRole("link", { name: /比等权多（百分点\/年）/ });
  await waitFor(() => expect(tile).toHaveTextContent("+4.52公开财报选股，回测：通过。95% 区间 +1.73 至 +7.31。有限制：2021 年以来只有 2.2。"));
  const region = screen.getByRole("region", { name: "研究结论" });
  expect(within(region).getByRole("list", { name: "限制" })).toHaveTextContent("2021 年以来只有 2.2。没有过多重检验。");
  expect(region).toHaveTextContent("每周选 50 只能不能跑赢等权？ 进行中。预计 2099-12-27 有结论。不用你做什么，结果出来后会写在这里。检验程序在工作台以外运行，这里看不到进度。");
  cleanup();
  serve({ "/register": { ...REGISTER, questions: [{ ...first, status: "registered", expected: "2099-12-27" }] } }); // nothing runs yet
  const waiting = await screen.findByRole("region", { name: "研究结论" });
  await waitFor(() => expect(waiting).toHaveTextContent("已登记，未运行。预计 2099-12-27 有结论。"));
  expect(waiting).not.toHaveTextContent(/不用你做什么|看不到进度/);
});

test.each([
  ["while the result files are being read again", { refreshing: true, refreshFailed: false }, "正在重新读取结果文件，可能还缺最新的结果。"],
  ["after an attempt to read them again that failed", { refreshing: false, refreshFailed: true }, "上一次重新读取结果文件失败，这里停在 2026-12-26 10:20（北京时间），可能缺最新的结果。"],
])("counts made %s say so, until there are newer ones", async (_, state, said) => {
  let index: Record<string, unknown> = { indexedAt: "2026-12-26T02:20:00+00:00", ...state };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => new Response(JSON.stringify({ status: "ready", data: String(input).includes("/paper/account") ? paperAccount() : [], issues: [], provenance: index }), { status: 200, headers: { "Content-Type": "application/json" } })));
  vi.useFakeTimers({ shouldAdvanceTime: true });
  try {
    render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><VNextDashboard /></MemoryRouter></QueryClientProvider>);
    const counts = await screen.findByRole("table", { name: "各结论的数量" });
    await waitFor(() => expect(within(counts).getByRole("row", { name: /^回测/ })).toHaveTextContent(said));
    expect(within(counts).getByRole("row", { name: /^模型/ })).not.toHaveTextContent("结果文件"); // read from their folders for every answer, not from the index
    index = { indexedAt: "2026-12-26T02:21:00+00:00", refreshing: false, refreshFailed: false };
    await vi.advanceTimersByTimeAsync(61_000); // nobody has to load the page again
    await waitFor(() => expect(within(counts).getByRole("row", { name: /^回测/ })).not.toHaveTextContent("结果文件"));
  } finally {
    vi.useRealTimers();
  }
});

test("the newest measured test speaks for the state of research, and passing it is not going live", async () => {
  const [first, second] = REGISTER.questions!;
  serve({ "/register": { ...REGISTER, questions: [{ ...first, excess: { point: 2.26, low: -6.9, high: 10.63 } }, { ...second, status: "passed", result: "通过。", backtestId: "bt_fund", excess: { point: 4.52, low: 1.73, high: 7.31 } }] } });
  const tile = await screen.findByRole("link", { name: /比等权多（百分点\/年）/ });
  await waitFor(() => expect(tile).toHaveTextContent(/\+4\.52公开财报选股，回测：通过。95% 区间 \+1\.73 至 \+7\.31。$/));
  expect(tile).toHaveAttribute("href", "/backtests?run=bt_fund");
  const region = screen.getByRole("region", { name: "研究结论" });
  expect(region).toHaveTextContent("通过收益检验只表示可以进入纸面跟踪和下一关检查。目前没有可以上线的策略。");
  expect(region).not.toHaveTextContent("没有策略通过预先登记的检验");
  // It was measured against another comparison than the goal, so the goal does not stand beside it.
  expect(within(region).getByRole("figure")).toHaveAccessibleName("比等权组合每年多 +4.52 个百分点，95% 区间 +1.73 到 +7.31");
  expect(region).not.toHaveTextContent("的目标按两个年化收益之差判断");
  expect(tile).not.toHaveTextContent("目标");
  expect(region).toHaveTextContent("这次的对照：同一批可选股票的等权组合。目标的对照：可交易股票的等权组合。所以两个数字不能直接相比。");
});

test("only failures of the last week count as this morning's work", () => {
  const now = Date.parse("2026-12-22T12:00:00Z");
  const job = (finishedAt: string, status = "failed"): JobSummary => ({ id: finishedAt, status, createdAt: finishedAt, finishedAt } as JobSummary);
  expect(recentFailures([job("2026-12-21T00:00:00Z"), job("2026-07-31T00:00:00Z"), job("2026-12-21T01:00:00Z", "rejected")], now).map((item) => item.id)).toEqual(["2026-12-21T00:00:00Z"]);
});

const HYBRID_RUN = {
  state: "published", verdict: "EFFECTIVE", inconclusive: false, excess: { point: 7, low: 2, high: 12 }, conditions: [{ id: "growth_10_above", label: "增长多 10", passed: false, measured: "差" }],
  priceSteps: { state: "checked", correction: -3, worse: "CANNOT TELL" }, model: { growth: 0.18, fall: 0.4 }, start: "2019-01-03", end: "2025-08-28", backtestId: "hybrid-run",
};
const STEPS = "按股价调整更正算，结论会变差，不能单独引用。";

test("the tile says whose figure it is with the years of its backtest, and a verdict not to be quoted alone says so there", async () => {
  const [first] = REGISTER.questions!;
  serve({
    "/register": { ...REGISTER, questions: [{ ...first, id: "ALPHA_C37", title: "混合模型", status: "effective", result: "有效。", backtestId: "hybrid-run", excess: { point: 7, low: 2, high: 12 } }] },
    "/backtests": [{ id: "hybrid-run", startDate: "2019-01-03", endDate: "2025-08-28" }],
    "/factors/model-result": HYBRID_RUN,
  });
  const tile = await screen.findByRole("link", { name: /比等权多（百分点\/年）/ });
  await waitFor(() => expect(tile).toHaveTextContent("混合模型，2019–2025 年回测："));
  await waitFor(() => expect(tile).toHaveTextContent(STEPS));
  await waitFor(() => expect(screen.getByRole("region", { name: "研究结论" })).toHaveTextContent(STEPS));
});
