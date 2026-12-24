import { useState, type ReactNode } from "react";
import type { DataCoverage } from "../../api/data";
import { useApi } from "../../hooks/useApi";
import { formatNumber, formatPercent } from "../../utils/format";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Fact } from "../workbench/parts";

/** A last day this much thinner than the days before it was probably not fully collected. */
const THIN_LAST_DAY = 0.05;

const DATE_COLUMNS = ["trade_date", "datetime", "date", "timestamp", "snapshot_time"];
const SYMBOL_COLUMNS = ["symbol", "code", "ts_code"];

export interface KeyColumns { dateColumn: string; symbolColumn: string }

/** The columns the check needs, or null for a table that is not one row per stock and time. */
export function keyColumns(columns: string[]): KeyColumns | null {
  const dateColumn = DATE_COLUMNS.find((name) => columns.includes(name));
  const symbolColumn = SYMBOL_COLUMNS.find((name) => columns.includes(name));
  return dateColumn && symbolColumn ? { dateColumn, symbolColumn } : null;
}

const count = (value: number): string => formatNumber(value, 0);

function Problem({ children }: { children: ReactNode }): JSX.Element {
  return <span className="ops-state" data-tone="warning">{children}</span>;
}

function Findings({ coverage }: { coverage: DataCoverage }): JSX.Element {
  const { missingSessions: missing, closedDays: closed, typicalDayRows: typical, lastDayRows: last } = coverage;
  const short = typical ? 1 - last / typical : 0;
  return (
    <dl className="atlas-facts">
      <Fact label="日期">{coverage.dateStart} 至 {coverage.dateEnd}</Fact>
      <Fact label="规模">{count(coverage.symbolCount)} 只股票，{count(coverage.rows)} 行</Fact>
      <Fact label="最后一天">
        {short > THIN_LAST_DAY ? <Problem>比平时少 {formatPercent(short, 0)}</Problem> : `${count(last)} 行`}
        <small>{typical === null ? "只有这一天，没有可以对比的。" : `${coverage.dateEnd} 有 ${count(last)} 行，之前 20 天通常 ${count(typical)} 行。`}</small>
      </Fact>
      <Fact label="重复">{coverage.duplicateKeys ? <Problem>{count(coverage.duplicateKeys)} 行</Problem> : "没有"}<small>同一只股票在同一时间出现多次才算重复。</small></Fact>
      <Fact label="缺的交易日">
        {missing === null ? "不知道" : missing.count ? <Problem>{count(missing.count)} 天</Problem> : "没有"}
        {missing === null ? <small>{coverage.calendarIssue}</small> : missing.count ? <small>最近的是 {missing.latest.slice(0, 3).join("、")}</small> : null}
      </Fact>
      {closed?.count ? <Fact label="休市日"><Problem>{count(closed.count)} 天有数据</Problem><small>{closed.latest.slice(0, 3).join("、")} 交易所没有开市。</small></Fact> : null}
      {coverage.unreadableRows ? <Fact label="读不出的行"><Problem>{count(coverage.unreadableRows)} 行</Problem><small>没有代码，或者日期读不出来。</small></Fact> : null}
    </dl>
  );
}

/** Reads every row of the table, so it runs only when asked. */
export function Coverage({ path, dateColumn, symbolColumn }: { path: string } & KeyColumns): JSX.Element {
  const [asked, setAsked] = useState(false);
  const check = useApi<DataCoverage>(["data-coverage"], asked ? "/data/coverage" : null, { path, dateColumn, symbolColumn });
  if (check.data) return <Findings coverage={check.data.data} />;
  return (
    <>
      <div className="atlas-row">
        <button type="button" className="atlas-action" disabled={check.isFetching} onClick={() => (asked ? void check.refetch() : setAsked(true))}>
          {check.isFetching ? "正在检查" : "检查覆盖和重复"}
        </button>
      </div>
      {check.error && !check.isFetching ? <TruthNotice tone="warning">{check.error.message}</TruthNotice> : null}
    </>
  );
}
