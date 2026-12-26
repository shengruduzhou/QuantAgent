import { expect, test } from "vitest";
import type { ApiResponse } from "../api/types";
import { untilIndexed, untilNewest } from "./useApi";

test("a list asks again until it is the newest: soon while the files are being read, once a minute after that failed", () => {
  expect(untilNewest({ refreshing: true, refreshFailed: false })).toBe(2_000);
  expect(untilNewest({ refreshing: false, refreshFailed: true })).toBe(60_000);
  expect(untilNewest({ refreshing: false, refreshFailed: false })).toBe(false);
  expect(untilNewest()).toBe(false);
});

test("a result list finds the state of its index beside the data", () => {
  const answer: ApiResponse<unknown[]> = { status: "ready", data: [], issues: [] };
  expect(untilIndexed.refetchInterval(undefined)).toBe(false); // no answer yet
  expect(untilIndexed.refetchInterval({ ...answer, provenance: { sourcePath: "x" } })).toBe(false);
  expect(untilIndexed.refetchInterval({ ...answer, provenance: { refreshing: true } })).toBe(2_000);
});
