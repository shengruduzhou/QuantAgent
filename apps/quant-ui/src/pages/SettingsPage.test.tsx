import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, expect, test, vi } from "vitest";
import type { ConnectionStatus } from "../api/types";
import { operationsHealth } from "../test/operationsHealth";
import { SettingsPage } from "./SettingsPage";

const connection = (overrides: Partial<ConnectionStatus>): ConnectionStatus => ({
  id: "tickflow", label: "TickFlow", note: "从网页补日行情。", variables: ["TICKFLOW_API_KEY"], connected: false, source: "none", fingerprints: {}, ...overrides,
});

function open(respond: (url: string, init?: RequestInit) => Response, health = (): Response => reply(operationsHealth())): ReturnType<typeof vi.fn> {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => (String(input).endsWith("/operations/health") ? health() : respond(String(input), init)));
  vi.stubGlobal("fetch", fetchMock);
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><SettingsPage /></MemoryRouter></QueryClientProvider>);
  return fetchMock;
}

const reply = (data: unknown, status = 200): Response => new Response(JSON.stringify(status === 200 ? { status: "ready", data, issues: [] } : { detail: data }), { status, headers: { "Content-Type": "application/json" } });

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("each provider says whether it is connected and where its key comes from", async () => {
  open(() => reply([
    connection({}),
    connection({ id: "hithink", label: "同花顺 Fuyao", variables: ["HITHINK_FINANCE_API_KEY"], connected: true, source: "environment", fingerprints: { HITHINK_FINANCE_API_KEY: "ab12cd34ef" } }),
    connection({ id: "openai", label: "OpenAI", variables: ["OPENAI_API_KEY"], connected: true, source: "session", fingerprints: { OPENAI_API_KEY: "0011223344" } }),
  ]));

  const tickflow = await screen.findByRole("region", { name: "TickFlow" });
  expect(within(tickflow).getByText("未连接")).toBeInTheDocument();
  const hithink = screen.getByRole("region", { name: "同花顺 Fuyao" });
  expect(within(hithink).getByText("已连接，来自服务器环境变量")).toBeInTheDocument();
  // The page cannot remove a key it does not hold.
  expect(within(hithink).queryByRole("button", { name: "移除密钥" })).toBeNull();
  expect(within(screen.getByRole("region", { name: "OpenAI" })).getByRole("button", { name: "移除密钥" })).toBeInTheDocument();
});

test("the page says which data is there without any key, and when that is unknown", async () => {
  open(() => reply([connection({})]));
  const data = await screen.findByRole("region", { name: "本机已有的数据" });
  expect(data).toHaveTextContent("不用在这里填密钥");
  expect(within(within(data).getByRole("row", { name: /^日行情面板/ })).getByText("2026-12-21")).toBeInTheDocument();
  cleanup();
  open(() => reply([connection({})]), () => reply("没有回答", 500));
  expect(await screen.findByText("读不到数据集状态")).toBeInTheDocument();
  expect(screen.queryByRole("region", { name: "本机已有的数据" })).toBeNull();
});

test("a key is sent in the request body and cleared from the form", async () => {
  let connected = false;
  const fetchMock = open((_url, init) => {
    if (init?.method === "POST") connected = true;
    return reply(init?.method === "POST" ? connection({ connected: true, source: "session" }) : [connection(connected ? { connected: true, source: "session", fingerprints: { TICKFLOW_API_KEY: "aa" } } : {})]);
  });
  const field = await screen.findByLabelText("TICKFLOW_API_KEY");
  expect(field).toHaveAttribute("type", "password");
  fireEvent.change(field, { target: { value: "secret-value" } });
  fireEvent.click(screen.getByRole("button", { name: "连接" }));

  expect(await screen.findByText("已连接，来自本次会话")).toBeInTheDocument();
  const [url, init] = fetchMock.mock.calls.find((call) => (call[1] as RequestInit | undefined)?.method === "POST") as [string, RequestInit];
  expect(url).not.toContain("secret-value");
  expect(JSON.parse(String(init.body))).toEqual({ credentials: { TICKFLOW_API_KEY: "secret-value" } });
  await waitFor(() => expect(screen.getByLabelText("TICKFLOW_API_KEY")).toHaveValue(""));
});

test("a refused key keeps what was typed and shows the reason", async () => {
  open((_url, init) => (init?.method === "POST" ? reply("invalid credential value for TICKFLOW_API_KEY", 422) : reply([connection({})])));
  fireEvent.change(await screen.findByLabelText("TICKFLOW_API_KEY"), { target: { value: "bad-secret" } });
  fireEvent.click(screen.getByRole("button", { name: "连接" }));

  expect(await screen.findByRole("alert")).toHaveTextContent("invalid credential value");
  expect(screen.getByLabelText("TICKFLOW_API_KEY")).toHaveValue("bad-secret");
  expect(screen.getByText("未连接")).toBeInTheDocument();
});
