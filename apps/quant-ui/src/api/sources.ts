import type { UseQueryResult } from "@tanstack/react-query";
import { useApi } from "../hooks/useApi";
import type { ApiResponse } from "./types";

/** What one check found, or all checks of a source together. ``limited``: not every year, day or check passed; ``unknown``: its result could not be read. */
export type SourceState = "passed" | "limited" | "failed" | "unchecked" | "unknown" | "missing";

export interface SourceCheck {
  label: string;
  state: SourceState;
  /** A check of every year or day: which of them did not pass. */
  except: Array<{ state: SourceState; of: string[] }>;
  figure: string | null;
}

/** One table, as its own manifest describes it. What the manifest does not say is null. */
export interface SourceTable {
  /** Only where a source has several. */
  label: string | null;
  tablePath: string;
  manifestPath: string;
  found: boolean;
  /** False where all its rows stand in another table of the source too. */
  counted: boolean;
  rows: number | null;
  dateStart: string | null;
  dateEnd: string | null;
  builtAt: string | null;
  fingerprint: string | null;
}

export interface DataSource {
  id: string;
  subject: string;
  label: string;
  /** What one row is. */
  row: string;
  holds: string;
  supplier: string;
  terms: string | null;
  limits: string[];
  /** Ids of the research questions in the register. */
  usedBy: string[];
  renewal: string;
  commands: string[];
  tables: SourceTable[];
  /** Of the tables that count, together. */
  rows: number | null;
  /** 0: not a table of stocks. */
  stocks: number | null;
  dateStart: string | null;
  dateEnd: string | null;
  /** The number of trading days, where every day is a file of its own. */
  days: number | null;
  result: SourceState;
  checks: SourceCheck[];
  /** The checks were made on another version of a table. */
  otherVersion: boolean;
  /** The files that the results were read from. */
  checksPaths: string[];
}

/** `GET /api/data/sources` */
export interface DataSources {
  /** Null when the list itself cannot be read. */
  sources: DataSource[] | null;
  /** The last day whose returns research may use, as the research panel records it. */
  returnsUntil: string | null;
  /** The first day of the blinded test. */
  blindFrom: string;
  sourcePath: string;
}

export const useDataSources = (): UseQueryResult<ApiResponse<DataSources>, Error> => useApi<DataSources>(["data-sources"], "/data/sources");
