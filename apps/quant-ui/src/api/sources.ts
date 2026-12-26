import type { UseQueryResult } from "@tanstack/react-query";
import { useApi } from "../hooks/useApi";
import type { ApiResponse } from "./types";

/** What one check found, or all checks of a source together. ``limited``: not for every year, day or row, or not every check. */
export type SourceState = "passed" | "limited" | "failed" | "unmeasured";
/** What a check is made for one by one: every year, every trading day, every time the source was fetched. */
export type PartKind = "year" | "day" | "time";

/** The years or days that a check did not pass, or could not be made in, as unbroken runs: the first and the last of each. */
export interface Apart {
  state: "failed" | "unmeasured";
  count: number;
  /** Of how many years or days. */
  of: number;
  runs: Array<[string, string]>;
}

export interface SourceCheck {
  label: string;
  state: SourceState;
  by: PartKind | null;
  parts: number;
  apart: Apart[];
  figure: string | null;
  /** Not every row could be compared. */
  inPart: boolean;
  /** The share of the rows that could; null where nobody knows of how many it was. */
  reached: number | null;
  /** The check file does not say on which version of the table it was made. */
  unnamed: boolean;
  /** Why it was never made, where that is known. */
  unmade: string | null;
  /** Why this failure limits the table without making it useless. */
  minor: string | null;
}

/** One table, as its own manifest describes it. What the manifest does not say is null. */
export interface SourceTable {
  /** Only where a source has several. */
  label: string | null;
  tablePath: string;
  manifestPath: string;
  found: boolean;
  /** Whether its manifest can be read. */
  readable: boolean;
  rows: number | null;
  stocks: number | null;
  dateStart: string | null;
  dateEnd: string | null;
  builtAt: string | null;
  /** The fingerprint of the file, or its first digits, and the command that computes it. */
  sha256: string | null;
  sha256Command: string | null;
  /** The fingerprint of what the table holds: no program on the shell computes it. */
  contentHash: string | null;
}

/** What somebody has to do to renew a source. */
export interface ByHand {
  often: string;
  note: string;
  done: string | null;
  /** The last day the source has. */
  through: string | null;
  /** The day on which it is due next; null without a trading calendar. */
  next: string | null;
  /** The session before whose opening it has to be done, where it cannot be made up for later. */
  until: string | null;
  /** Whether what was missed can still be fetched later. */
  canWait: boolean;
  steps: Array<{ does: string | null; command: string }>;
}

export interface DataSource {
  id: string;
  subject: string;
  label: string;
  /** The name of the version in the documents, such as r33. */
  version: string | null;
  /** What one row is. */
  row: string;
  holds: string;
  supplier: string;
  terms: string | null;
  limits: string[];
  /** Ids of the research questions in the register. */
  usedBy: string[];
  renewal: string;
  /** Null where a job renews it, or nobody has to. */
  byHand: ByHand | null;
  tables: SourceTable[];
  /** Of its largest table. */
  rows: number | null;
  /** 0: not a table of stocks. */
  stocks: number | null;
  dateStart: string | null;
  dateEnd: string | null;
  /** The trading days since its first one that it lacks and nobody can save any more. */
  lost: string[];
  result: SourceState;
  /** Why nothing is known, or not everything: a file is gone, a manifest cannot be read, the checks were made on another version. */
  problem: "missing" | "unreadable" | "otherVersion" | null;
  by: PartKind | null;
  /** The years or days that one of its partly passed checks missed. */
  apart: Apart[];
  checks: SourceCheck[];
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
