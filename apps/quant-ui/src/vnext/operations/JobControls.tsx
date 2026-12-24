import { useMutation, useQueryClient, type QueryClient } from "@tanstack/react-query";
import { apiPost } from "../../api/client";
import type { JobSummary } from "../../api/types";
import { isActive } from "../../domain/jobs";
import { t } from "../../i18n";

type Action = "pause" | "resume" | "cancel" | "retry";

/** Reload everything that shows a job. */
export const refreshJobs = (client: QueryClient): Promise<unknown> =>
  Promise.all([["global-activity-jobs"], ["strategy-runs"], ["strategy-run"]].map((queryKey) => client.invalidateQueries({ queryKey })));

/** Pause, resume, stop, retry: one implementation for the dock and the runs page. */
export function JobControls({ job }: { job: JobSummary }): JSX.Element {
  const queryClient = useQueryClient();
  const request = useMutation({
    mutationFn: (action: Action) => apiPost(`/jobs/${job.id}/${action}`, {}),
    onSettled: () => refreshJobs(queryClient),
  });
  const button = (action: Action, label: string): JSX.Element => (
    <button type="button" className="atlas-action" disabled={request.isPending} onClick={() => request.mutate(action)}>{label}</button>
  );
  return (
    <>
      {job.status === "running" ? button("pause", t("暂停")) : null}
      {job.status === "paused" ? button("resume", t("继续")) : null}
      {isActive(job) ? button("cancel", t("停止")) : null}
      {job.canRetry ? button("retry", t("重试")) : null}
      {job.status === "paused" ? <p className="job-note">{t("暂停不会释放资源：进程仍占用内存和显存，要释放请停止任务。")}</p> : null}
      {request.error ? <p className="job-note" role="alert">{request.error.message}</p> : null}
    </>
  );
}
