/**
 * Every page against a running API. Tests with invented answers cannot notice
 * that the real ones have changed shape. Skipped unless a server is named:
 *
 *   QUANT_UI_LIVE_API=http://127.0.0.1:8000 npx vitest run src/vnext/live.test.tsx
 */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, test, vi } from "vitest";
import { WorkspaceRoutes } from "./shell/WorkspaceRoutes";
import { vnextModules } from "./workspace/modules";

vi.mock("../components/EChart", () => ({ EChart: () => <div data-testid="chart" /> }));

const SERVER = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env.QUANT_UI_LIVE_API;

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe.runIf(SERVER)("against a running server", () => {
  test.each(vnextModules.map(({ label, path }) => [label, path]))("%s shows what the server really sends", async (_, path) => {
    const nativeFetch = globalThis.fetch;
    vi.stubGlobal("fetch", (input: RequestInfo | URL, init?: RequestInit) => {
      const { pathname, search } = new URL(String(input), "http://page");
      return nativeFetch(`${SERVER}${pathname}${search}`, { method: init?.method, body: init?.body, headers: init?.headers });
    });
    vi.stubGlobal("EventSource", class { addEventListener(): void {} close(): void {} });
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const { container } = render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={[path]}><WorkspaceRoutes location={path} /></MemoryRouter>
      </QueryClientProvider>,
    );
    await waitFor(() => {
      expect(container.querySelector("h1")).toBeInTheDocument();
      expect(container.querySelector(".state-loading")).toBeNull();
      expect(client.isFetching()).toBe(0);
    }, { timeout: 30_000 });

    expect(client.getQueryCache().getAll().filter(({ state }) => state.error).map(({ queryKey, state }) => `${queryKey}: ${state.error}`)).toEqual([]);
    expect(container.querySelector(".state-error, .error-boundary-panel")).toBeNull();
  }, 40_000);
});
