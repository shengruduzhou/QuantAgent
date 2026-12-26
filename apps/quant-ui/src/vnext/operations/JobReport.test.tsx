import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, test } from "vitest";
import type { JobSummary } from "../../api/types";
import { JobFailure } from "./JobReport";

afterEach(cleanup);

const failed = (detail: string, logTail: string[]): JobSummary => ({
  id: "job_1", type: "strategy", status: "failed", commandId: "run-full-real-training-v7", createdAt: "2026-08-01T03:15:00+00:00", outputPaths: [],
  failure: { code: "unclassified", title: "未归类失败", detail, remediation: "查看日志。", retryable: false, logTail, exitCode: 1 },
});

test("what the program wrote is folded; the reason in words and the next step are not", () => {
  render(<JobFailure job={failed("ValueError: [{'id': 'none_top_10'}]", [])} />);
  const region = screen.getByRole("region", { name: "失败原因" });
  expect(region).toHaveTextContent("未归类失败退出码 1下一步查看日志。错误原文");
  expect(screen.getByText(/^ValueError/).closest("details")).not.toHaveAttribute("open");
  expect(screen.getByText("查看日志。").closest("details")).toBeNull();
});

test("a long exception is cut only when the log below has all of it", () => {
  const exception = `ValueError: every candidate failed: ${"x".repeat(1200)}`;
  const { rerender } = render(<JobFailure job={failed(exception, [exception])} />);
  expect(screen.getByRole("region", { name: "失败原因" })).toHaveTextContent("全文在日志里");
  expect(screen.getByText(/^ValueError: every candidate failed: x+…$/)).toBeInTheDocument();

  rerender(<JobFailure job={failed(exception, [])} />);
  expect(screen.getByText(exception)).toBeInTheDocument();
  expect(screen.queryByText("全文在日志里。")).not.toBeInTheDocument();
});
