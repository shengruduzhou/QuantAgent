import { afterEach, expect, test, vi } from "vitest";
import { compactApiErrorPayload } from "./client";

afterEach(() => {
  localStorage.clear();
  vi.resetModules();
  vi.unstubAllGlobals();
});

test.each([["zh", "zh-CN"], ["en", "en-US"]])("reading, saving and deleting all ask for the language of the page (%s)", async (language, asked) => {
  localStorage.setItem("quantagent.language", language);
  vi.resetModules();
  const fetch = vi.fn(async (_url: URL, _init: RequestInit) => new Response("{}"));
  vi.stubGlobal("fetch", fetch);
  const { apiDelete, apiGet, apiPost } = await import("./client");
  await Promise.all([apiGet("/jobs"), apiPost("/feedback", {}), apiDelete("/jobs/job_1")]);
  expect(fetch.mock.calls.map(([, init]) => [init.method ?? "GET", new Headers(init.headers).get("Accept-Language")])).toEqual([["GET", asked], ["POST", asked], ["DELETE", asked]]);
});

test("compacts FastAPI validation issues without echoing request input", () => {
  const result = compactApiErrorPayload(JSON.stringify({
    detail: [{
      loc: ["body", "primaryHorizon"],
      msg: "Value error, primaryHorizon must be included in horizons",
      input: {
        marketPanelPath: "runtime/private/large-input.parquet",
        labelsPath: "must-never-render",
      },
    }],
  }), 422);

  expect(result.message).toBe(
    "primaryHorizon: primaryHorizon must be included in horizons",
  );
  expect(result.message).not.toContain("marketPanelPath");
  expect(result.message).not.toContain("must-never-render");
});

test("compacts governed launch errors into actionable lines", () => {
  const result = compactApiErrorPayload(JSON.stringify({
    detail: {
      message: "strategy validation and Human Gate are required",
      errors: ["labelsPath: missing forward_return_10d"],
      warnings: ["research only"],
    },
  }), 422);

  expect(result.issues).toEqual([
    "strategy validation and Human Gate are required",
    "labelsPath: missing forward_return_10d",
  ]);
});
