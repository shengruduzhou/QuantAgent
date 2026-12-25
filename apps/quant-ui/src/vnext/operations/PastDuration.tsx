import type { JobSummary } from "../../api/types";
import { useApi } from "../../hooks/useApi";
import { formatDuration } from "../../utils/format";
import { t } from "../../i18n";
import { Fact } from "../workbench/parts";

/**
 * How long the next run may take: the median of the finished runs of the same command, and how many there were.
 * `like` leaves out runs of another size, and `basis` says so. Without a finished run the time is unknown.
 */
export function PastDuration({ command, like = () => true, basis }: { command: string; like?: (parameters: Record<string, unknown>) => boolean; basis?: string }): JSX.Element {
  const query = useApi<JobSummary[]>(["global-activity-jobs"], "/jobs", undefined, { staleTime: 2_000 });
  const took = (query.data?.data ?? [])
    .filter((job) => job.commandId === command && ["succeeded", "rejected"].includes(job.status) && like(job.parameters ?? {}))
    .flatMap(({ elapsedSeconds }) => (elapsedSeconds == null ? [] : [elapsedSeconds]))
    .sort((a, b) => a - b);
  const median = (took[Math.floor((took.length - 1) / 2)] + took[Math.ceil((took.length - 1) / 2)]) / 2;
  return (
    <Fact label={t("要多久")}>
      {took.length ? <>{t("约 {0}", formatDuration(median))}<small>{t("跑完的 {0} 次运行的中位数，最短 {1}，最长 {2}。", took.length, formatDuration(took[0]), formatDuration(took[took.length - 1]))}</small>{basis ? <small>{basis}</small> : null}</>
        : query.isPending ? t("正在读取") : query.error ? t("读不到过去的任务，时间未知") : t("没有可参照的运行，时间未知")}
    </Fact>
  );
}
