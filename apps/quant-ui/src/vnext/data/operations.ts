import type { JobSummary } from "../../api/types";
import { chinaStamp } from "../../domain/jobs";
import { t } from "../../i18n";

export type OperationId = "tickflow" | "akshare" | "record" | "import" | "export";
type Parameters = Record<string, string | number | boolean>;

export interface Draft {
  operation: OperationId;
  symbols: string;
  start: string;
  end: string;
  seconds: number;
  snapshots: number;
  source: string;
  dateColumn: string;
  symbolColumn: string;
  format: "parquet" | "csv";
  network: boolean;
}

interface Operation {
  id: OperationId;
  label: string;
  commandId: string;
  network: boolean;
  /** What comes out, and what a reader could wrongly assume about it. */
  about: string;
}

const NOT_IN_PIPELINE = t("不会进入每日流水线，也不会改变认证研究集。");

export const OPERATIONS: Operation[] = [
  { id: "tickflow", label: t("下载日行情（TickFlow）"), commandId: "fetch-tickflow-daily", network: true, about: t("日线。价格和成交量都没有复权，成交量单位是手。{0}", NOT_IN_PIPELINE) },
  { id: "akshare", label: t("下载日行情（AkShare）"), commandId: "build-akshare-market-panel-v7", network: true, about: t("日线。价格和成交量都没有复权，成交量单位是股。{0}", NOT_IN_PIPELINE) },
  { id: "record", label: t("录制实时报价（TickFlow）"), commandId: "record-tickflow-quotes", network: true, about: t("从现在起每隔一段时间存一次报价，15:00 收盘后停止。不是逐笔成交，过去的报价补不回来。") },
  { id: "import", label: t("导入服务器上的文件"), commandId: "data-manager-transfer", network: false, about: t("去掉重复的行，以及没有代码或日期的行。原文件不动。") },
  { id: "export", label: t("导出一部分数据"), commandId: "data-manager-transfer", network: false, about: t("按股票和日期筛选后另存一份。文件留在服务器上，网页不下载。") },
];

export const operationOf = (id: OperationId): Operation => OPERATIONS.find((item) => item.id === id) as Operation;

const DAY_MS = 86_400_000;
const chinaDate = (now: Date, daysAgo = 0): string => new Date(now.getTime() + 8 * 3_600_000 - daysAgo * DAY_MS).toISOString().slice(0, 10);

export function defaultDraft(now = new Date()): Draft {
  return {
    operation: "tickflow", symbols: "", start: chinaDate(now, 365), end: chinaDate(now), seconds: 60, snapshots: 10,
    source: "", dateColumn: "trade_date", symbolColumn: "symbol", format: "parquet", network: false,
  };
}

const CODE = /^\d{6}\.(SH|SZ|BJ)$/;

/** Codes separated by anything a person pastes; the rest is handed back, not dropped. */
export function readSymbols(text: string): { codes: string[]; unreadable: string[] } {
  const items = [...new Set(text.toUpperCase().split(/[\s,，、;；]+/).filter(Boolean))];
  return { codes: items.filter((item) => CODE.test(item)), unreadable: items.filter((item) => !CODE.test(item)) };
}

/** Where the result goes. Every start gets a directory of its own, so nothing is replaced. */
export function outputOf(draft: Draft, stamp: string): string {
  if (draft.operation === "record") return "runtime/data/v7/silver/tick_snapshots";
  if (draft.operation !== "export") return `runtime/data/imported/${stamp}-${draft.operation}/bars.parquet`;
  const name = draft.source.split("/").at(-1)?.replace(/\.\w+$/, "") || "data";
  return `runtime/exports/${stamp}/${name}.${draft.format}`;
}

/** Why the operation cannot start yet, or null. */
export function obstacle(draft: Draft, tickflowKey: boolean): string | null {
  const { codes, unreadable } = readSymbols(draft.symbols);
  const fetches = operationOf(draft.operation).network;
  if (draft.operation === "record" && !tickflowKey) return t("实时报价要用 TickFlow 密钥。先到“数据源密钥”页填写。");
  // An import takes the whole file and shows no code field, so text left in it must not block.
  if (unreadable.length && draft.operation !== "import") return t("看不懂的代码：{0}。要写成 600519.SH 这样。", unreadable.slice(0, 5).join(t("、")));
  if (fetches && !codes.length) return t("先填股票代码。");
  if (!fetches && !draft.source) return draft.operation === "import" ? t("先选要导入的文件。") : t("先填要导出的文件。");
  if (draft.start && draft.end && draft.start > draft.end) return t("开始日期晚于结束日期。");
  if ((draft.operation === "tickflow" || draft.operation === "akshare") && !(draft.start && draft.end)) return t("先填开始和结束日期。");
  return fetches && !draft.network ? t("要联网。请先勾选允许联网。") : null;
}

export function dataRequest(draft: Draft, now = new Date()): { commandId: string; parameters: Parameters } {
  const { commandId } = operationOf(draft.operation);
  const output = outputOf(draft, chinaStamp(now));
  const symbols = readSymbols(draft.symbols).codes.join(",");
  const days = { start_date: draft.start, end_date: draft.end };
  const columns = { date_column: draft.dateColumn, symbol_column: draft.symbolColumn };
  const parameters: Record<OperationId, Parameters> = {
    tickflow: { symbols, ...days, output, allow_network: true },
    // Without a root of its own the command replaces the live panel's manifest.
    akshare: { symbols, ...days, output_root: output.slice(0, output.lastIndexOf("/")), output, allow_network: true },
    record: { symbols, loop_seconds: draft.seconds, max_iterations: draft.snapshots, allow_network: true },
    import: { operation: "import", source: draft.source, output, ...columns },
    export: { operation: "export", source: draft.source, output, ...columns, ...days, symbols },
  };
  return { commandId, parameters: Object.fromEntries(Object.entries(parameters[draft.operation]).filter(([, value]) => value !== "")) };
}

/** A finished job's file, when it left one. */
export const resultPath = (job: JobSummary): string | null => (job.status === "succeeded" ? job.outputPaths.at(-1) ?? null : null);
