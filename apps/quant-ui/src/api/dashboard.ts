import type { UseQueryResult } from "@tanstack/react-query";
import { useApi } from "../hooks/useApi";
import type { ApiResponse } from "./types";

/** One session, of the stocks tracked here or of the whole market. A flag nobody measured is null, not 0. */
export interface MarketSession {
  date: string; stocks: number; up: number; down: number; flat: number;
  limitUp: number | null; limitDown: number | null; median: number | null; valueTraded: number | null;
}

export interface StockDay { symbol: string; name: string | null; close: number; change: number | null; valueTraded: number | null }

export interface IndustryDay { /** What a request needs. */ name: string; /** The same in the reader's language. */ label: string; stocks: number; up: number; median: number | null; valueTraded: number | null }

export interface MarketDay {
  /** The newest session, of `wholeMarket`, `industries` and `mostTraded`. */
  date: string;
  /** Every stock that traded on `date`; null without a closing snapshot of it: the industries then hold the tracked stocks only. */
  wholeMarket: (MarketSession & { /** null when the day before has no snapshot. */ valueTradedBefore: number | null; sourcePath: string }) | null;
  /** The stocks of the local daily panel, which `sessions` count: its last session, how many it is behind `date` (null: the calendar does not say),
   *  the day around whose noon it gets `date`, and what it lacks, in words. */
  tracked: { date: string; sessionsBehind: number | null; pricesOn: string; stocks: number; without: string[] };
  sessions: MarketSession[];
  /** null when the classification cannot be read. */
  industries: { rows: IndustryDay[]; unclassified: number; asOf: string | null } | null;
  mostTraded: StockDay[];
  sourcePath: string;
}

export interface ScheduledJob {
  id: string; title: string; purpose: string;
  /** Beijing time. */
  at: string;
  /** ran = the file the job writes is newer than its last start; it says nothing about the result. useless = it starts, but produces nothing. */
  state: "running" | "ran" | "starting" | "missed" | "useless";
  lastRunAt: string | null; nextRunAt: string; tracePath: string;
}

export interface MachineLoad {
  cpuPercent: number | null; memoryPercent: number | null; memoryUsedBytes: number | null; memoryTotalBytes: number | null;
  diskFreeBytes: number | null; diskTotalBytes: number | null;
  gpus: Array<{ index: number; name: string; utilizationPercent: number; memoryUsedMiB: number; memoryTotalMiB: number; temperatureC: number }>;
}

export const useMarketDay = (): UseQueryResult<ApiResponse<MarketDay | null>, Error> =>
  useApi<MarketDay | null>(["market-day"], "/market/day", undefined, { refetchInterval: 300_000, staleTime: 120_000 });
export const useIndustry = (name: string | null): UseQueryResult<ApiResponse<StockDay[] | null>, Error> =>
  useApi<StockDay[] | null>(["market-industry", name], name ? `/market/industries/${encodeURIComponent(name)}` : null, undefined, { staleTime: 120_000 });
export const useSchedule = (): UseQueryResult<ApiResponse<ScheduledJob[]>, Error> =>
  useApi<ScheduledJob[]>(["schedule"], "/operations/schedule", undefined, { refetchInterval: 60_000, staleTime: 30_000 });
export const useMachineLoad = (): UseQueryResult<ApiResponse<MachineLoad>, Error> =>
  useApi<MachineLoad>(["machine-load"], "/system/resources", undefined, { refetchInterval: 15_000, staleTime: 10_000 });
