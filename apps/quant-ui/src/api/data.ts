/** What /system/runtime-index, /data/* and /system/runtime-cleanup return. */
import type { IndexState } from "./types";

export interface RuntimeFile {
  id: string;
  kind: string;
  name: string;
  path: string;
  sizeBytes: number;
  modifiedAt: string;
  /** Only from a manifest about this very file. */
  rows: number | null;
  dateStart: string | null;
  dateEnd: string | null;
  validationStatus: "verified" | "unverified" | "invalid";
  manifestPath: string | null;
  producer: string | null;
  upstreamPaths: string[];
  issues: Array<{ code: string; message: string }>;
  /** More than one: the entry stands for a directory of shards. */
  fileCount: number;
}

export interface FileIndex extends IndexState {
  items: RuntimeFile[];
  total: number;
  page: number;
  pageSize: number;
  hasNext: boolean;
  /** Matches of each kind across the whole search, not only this page. */
  kinds: Record<string, number>;
}

export interface TablePreview {
  columns: Array<{ name: string; dtype: string | null }>;
  /** The first rows, with at most the first fifty columns. */
  rows: Array<Record<string, unknown>>;
}

export type FilePreview = TablePreview | { text: string; truncated: boolean };

interface Days {
  count: number;
  /** The oldest one; null without any. */
  first: string | null;
  /** Newest first. */
  latest: string[];
}

/** `GET /api/data/extent`. No period where the file has no column of dates. */
export type DataExtent = Pick<DataCoverage, "rows" | "symbolCount"> & { dateStart: string | null; dateEnd: string | null };

export interface DataCoverage {
  path: string;
  rows: number;
  unreadableRows: number;
  symbolCount: number;
  /** How many of them have a row on the last day. */
  lastDaySymbols: number;
  dateStart: string;
  dateEnd: string;
  lastDayRows: number;
  /** Median of the days before the last one; null when there are none. */
  typicalDayRows: number | null;
  duplicateKeys: number;
  /** Null when no calendar covers the file: unknown, not zero. */
  missingSessions: Days | null;
  closedDays: Days | null;
  calendarIssue: string | null;
}

/** `GET /api/data/unexplained-gaps`: the stocks behind the numbers of the check of completeness. */
export interface UnexplainedGaps {
  since: string;
  through: string;
  /** ``stopped``: no price came after the gap; the others go on. */
  stocks: Array<{ symbol: string; name: string | null; stopped: boolean; days: number; first: string; last: string }>;
  sourcePath: string;
}

export interface QuarantineFile {
  path: string;
  sizeBytes: number;
  modifiedAt: string;
}

export interface CleanupAnalysis {
  runtimeSizeBytes: number;
  diskFreeBytes: number;
  diskTotalBytes: number;
  /** Largest directories first. */
  usage: Array<{ path: string; sizeBytes: number }>;
  candidates: Array<{ id: string; label: string; reason: string; fileCount: number; sizeBytes: number; directory: string }>;
}

export interface CleanupResult {
  deletedFiles: number;
  freedBytes: number;
  errors: Array<{ path: string; message: string }>;
  auditPath: string;
}
