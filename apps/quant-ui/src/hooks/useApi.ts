import { keepPreviousData, useQuery, type UseQueryResult } from "@tanstack/react-query";
import { apiGet } from "../api/client";
import type { ApiResponse, IndexState } from "../api/types";

interface ApiQueryOptions<T> {
  /** Milliseconds, or a decision made from the last answer. */
  refetchInterval?: number | false | ((last: ApiResponse<T> | undefined) => number | false);
  staleTime?: number;
  /** Show the last answer while the next search runs, instead of a blank list. */
  keepPrevious?: boolean;
}

/** When to ask again for a list that may lack the newest files: soon while the API reads the folder again, and once a minute
 *  after that failed, for it starts no other attempt before. */
export const untilNewest = (index?: Partial<IndexState>): number | false => (index?.refreshing ? 2_000 : index?.refreshFailed ? 60_000 : false);

/** For a list that names its index in `provenance`. */
export const untilIndexed = { refetchInterval: (last: ApiResponse<unknown> | undefined): number | false => untilNewest(last?.provenance) };

export function useApi<T>(
  key: readonly unknown[],
  path: string | null,
  params?: Record<string, string | number | boolean | null | undefined>,
  options?: ApiQueryOptions<T>,
): UseQueryResult<ApiResponse<T>, Error> {
  const interval = options?.refetchInterval;
  return useQuery({
    queryKey: [...key, params],
    queryFn: ({ signal }) => apiGet<T>(path as string, params, signal),
    enabled: Boolean(path),
    refetchInterval: typeof interval === "function" ? ({ state }) => interval(state.data) : interval,
    staleTime: options?.staleTime,
    placeholderData: options?.keepPrevious ? keepPreviousData : undefined,
  });
}
