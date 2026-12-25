import { useEffect, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { apiEventSourceUrl } from "../api/client";
import { refreshJobs } from "../domain/jobs";
import { t } from "../i18n";

const TERMINAL = new Set(["succeeded", "failed", "cancelled", "rejected", "blocked"]);
const MAX_LINES = 800;

/** The log of a running job, line by line. What the job is comes from `/jobs`; a new status only says to read it again. */
export function useJobStream(jobId: string | null): { lines: string[]; error: string } {
  const queryClient = useQueryClient();
  const [lines, setLines] = useState<string[]>([]);
  const [error, setError] = useState("");

  useEffect(() => {
    setLines([]);
    setError("");
    if (!jobId) return undefined;
    let seen = "";
    const source = new EventSource(apiEventSourceUrl(`/jobs/${jobId}/stream`));
    source.onopen = () => setError("");
    source.addEventListener("log", (event) => {
      try {
        const payload = JSON.parse((event as MessageEvent<string>).data) as { line?: string };
        if (payload.line !== undefined) {
          setLines((current) => [...current, payload.line as string].slice(-MAX_LINES));
        }
      } catch {
        setError(t("任务日志流格式无效"));
      }
    });
    source.addEventListener("status", (event) => {
      try {
        const { status } = JSON.parse((event as MessageEvent<string>).data) as { status: string };
        if (status !== seen) void refreshJobs(queryClient);
        seen = status;
        if (TERMINAL.has(status)) source.close();
      } catch {
        setError(t("任务状态流格式无效"));
      }
    });
    source.onerror = () => setError(t("实时流暂时断开；任务仍可在任务中心查询。"));
    return () => source.close();
  }, [jobId, queryClient]);

  return { lines, error };
}
