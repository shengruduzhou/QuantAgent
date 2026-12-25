import type { UseQueryResult } from "@tanstack/react-query";
import type { ApiResponse, JobSummary } from "../api/types";
import { JOBS_QUERY } from "../domain/jobs";
import { useApi } from "./useApi";

/** The list of jobs, one cache entry for every page. */
export const useJobs = (): UseQueryResult<ApiResponse<JobSummary[]>, Error> =>
  useApi<JobSummary[]>(JOBS_QUERY, "/jobs", undefined, { refetchInterval: 5_000, staleTime: 2_000 });
