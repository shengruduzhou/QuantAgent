import type { OperationsHealth, PipelineStatus } from "../api/operations";
import { useApi } from "./useApi";
import { t } from "../i18n";

export interface OperationsHealthView {
  /** `loading` only before the first answer; every failure reads as `unknown`. */
  status: PipelineStatus | "loading";
  health?: OperationsHealth;
  error?: string;
  retry: () => void;
}

/**
 * One cache entry shared by the landing page, the command bar and the dock.
 *
 * react-query keeps the previous payload when a refresh fails. Showing it would
 * let a dead API display the last healthy state, so a failed refresh is unknown.
 */
export function useOperationsHealth(): OperationsHealthView {
  const query = useApi<OperationsHealth>(["operations-health"], "/operations/health", undefined, { refetchInterval: 60_000, staleTime: 30_000 });
  const retry = (): void => void query.refetch();
  if (query.isPending) return { status: "loading", retry };
  const health = query.data?.data;
  if (query.isError || !health?.pipeline) {
    return { status: "unknown", error: query.error?.message ?? t("响应里没有流水线状态"), retry };
  }
  return { status: health.pipeline.status, health, retry };
}
