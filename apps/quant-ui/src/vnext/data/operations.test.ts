import { describe, expect, test } from "vitest";
import { dataRequest, defaultDraft, obstacle, outputOf, readSymbols, type Draft } from "./operations";

/** 2026-12-22 23:30 in London is already the 23rd in Shanghai. */
const NOW = new Date("2026-12-22T23:30:00Z");
const draft = (change: Partial<Draft>): Draft => ({ ...defaultDraft(NOW), symbols: "600519.SH", network: true, ...change });

describe("data operations", () => {
  test("days and directories use China time", () => {
    expect(defaultDraft(NOW)).toMatchObject({ start: "2025-12-23", end: "2026-12-23", network: false });
    expect(outputOf(draft({}), "20261223-073000")).toBe("runtime/data/imported/20261223-073000-tickflow/bars.parquet");
  });

  test("codes are read from any pasted list, and what is not a code is handed back", () => {
    expect(readSymbols("600519.sh，000001.SZ\n920819.BJ 600519.SH;腾讯 00700.HK")).toEqual({
      codes: ["600519.SH", "000001.SZ", "920819.BJ"], unreadable: ["腾讯", "00700.HK"],
    });
  });

  test.each<[string, Partial<Draft>, string | null]>([
    ["a complete download", {}, null],
    ["no code", { symbols: " " }, "先填股票代码。"],
    ["a code nobody can read", { symbols: "600519" }, "看不懂的代码：600519。要写成 600519.SH 这样。"],
    ["days in the wrong order", { start: "2026-12-24" }, "开始日期晚于结束日期。"],
    ["a cleared day", { end: "" }, "先填开始和结束日期。"],
    ["no consent", { network: false }, "要联网。请先勾选允许联网。"],
    ["recording without a key", { operation: "record" }, "实时报价要用 TickFlow 密钥。先到“数据源密钥”页填写。"],
    ["an import without a file", { operation: "import", symbols: "" }, "先选要导入的文件。"],
    ["an import after typing a wrong code elsewhere", { operation: "import", symbols: "腾讯", source: "runtime/import_quarantine/a.csv" }, null],
    ["an export of everything", { operation: "export", symbols: "", network: false, source: "runtime/x.parquet", start: "", end: "" }, null],
  ])("%s", (_, change, reason) => {
    expect(obstacle(draft(change), false)).toBe(reason);
  });

  test("recording starts once there is a key", () => {
    expect(obstacle(draft({ operation: "record" }), true)).toBeNull();
  });

  test("an AkShare download names a root of its own, so it cannot replace the live manifest", () => {
    expect(dataRequest(draft({ operation: "akshare" }), NOW)).toEqual({
      commandId: "build-akshare-market-panel-v7",
      parameters: {
        symbols: "600519.SH", start_date: "2025-12-23", end_date: "2026-12-23", allow_network: true,
        output_root: "runtime/data/imported/20261223-073000-akshare", output: "runtime/data/imported/20261223-073000-akshare/bars.parquet",
      },
    });
  });

  test("an export sends only the filters that were filled in", () => {
    const request = dataRequest(draft({ operation: "export", symbols: "", start: "", end: "2026-01-31", format: "csv", source: "runtime/data/v7/silver/market_panel/market_panel.parquet" }), NOW);
    expect(request).toEqual({
      commandId: "data-manager-transfer",
      parameters: {
        operation: "export", source: "runtime/data/v7/silver/market_panel/market_panel.parquet", output: "runtime/exports/20261223-073000/market_panel.csv",
        date_column: "trade_date", symbol_column: "symbol", end_date: "2026-01-31",
      },
    });
  });
});
