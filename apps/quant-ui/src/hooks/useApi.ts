import { keepPreviousData, useQuery, type UseQueryResult } from "@tanstack/react-query";
import { apiGet } from "../api/client";
import type { ApiResponse } from "../api/types";

interface ApiQueryOptions<T> {
  /** Milliseconds, or a decision made from the last answer. */
  refetchInterval?: number | false | ((last: ApiResponse<T> | undefined) => number | false);
  staleTime?: number;
  /** Show the last answer while the next search runs, instead of a blank list. */
  keepPrevious?: boolean;
}

/** For a list made from the index of result files: while the API still reads the folder again, the list may lack the newest. */
export const untilIndexed = { refetchInterval: (last: ApiResponse<unknown> | undefined): number | false => (last?.provenance?.refreshing ? 2_000 : false) };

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
