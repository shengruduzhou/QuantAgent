import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { fetchPaperAccount, type PaperAccount, type PaperSubmission } from "../api/paperAccount";
import type { ApiResponse } from "../api/types";
import { useApi } from "./useApi";

/**
 * One cache entry for the paper account, shared by the command bar, the
 * decision overview, the T+1 workspace and the Risk page, so the workstation
 * polls `/api/paper/account` once rather than once per surface.
 */
export const PAPER_ACCOUNT_QUERY_KEY = ["paper-account"] as const;

export const PAPER_SUBMISSIONS_QUERY_KEY = ["paper-submissions"] as const;

export function usePaperSubmissions(): UseQueryResult<ApiResponse<PaperSubmission[]>, Error> {
  return useApi<PaperSubmission[]>(PAPER_SUBMISSIONS_QUERY_KEY, "/paper/submissions", undefined, { refetchInterval: 15_000 });
}

export function usePaperAccount(): UseQueryResult<ApiResponse<PaperAccount>, Error> {
  return useQuery({
    queryKey: PAPER_ACCOUNT_QUERY_KEY,
    queryFn: ({ signal }) => fetchPaperAccount(signal),
    refetchInterval: 15_000,
    staleTime: 5_000,
  });
}
