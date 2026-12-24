import { useState, type ReactNode } from "react";
import type { DataCoverage } from "../../api/data";
import { useApi } from "../../hooks/useApi";
import { formatNumber, formatPercent } from "../../utils/format";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Fact } from "../workbench/parts";
import { t } from "../../i18n";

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
      <Fact label={t("日期")}>{t("{0} 至 {1}", coverage.dateStart, coverage.dateEnd)}</Fact>
      <Fact label={t("规模")}>{t("{0} 只股票，{1} 行", count(coverage.symbolCount), count(coverage.rows))}</Fact>
      <Fact label={t("最后一天")}>
        {short > THIN_LAST_DAY ? <Problem>{t("比平时少 {0}", formatPercent(short, 0))}</Problem> : t("{0} 行", count(last))}
        <small>{typical === null ? t("只有这一天，没有可以对比的。") : t("{0} 有 {1} 行，之前 20 天通常 {2} 行。", coverage.dateEnd, count(last), count(typical))}</small>
      </Fact>
      <Fact label={t("重复")}>{coverage.duplicateKeys ? <Problem>{t("{0} 行", count(coverage.duplicateKeys))}</Problem> : t("没有")}<small>{t("同一只股票在同一时间出现多次才算重复。")}</small></Fact>
      <Fact label={t("缺的交易日")}>
        {missing === null ? t("不知道") : missing.count ? <Problem>{t("{0} 天", count(missing.count))}</Problem> : t("没有")}
        {missing === null ? <small>{coverage.calendarIssue}</small> : missing.count ? <small>{t("最近的是 {0}", missing.latest.slice(0, 3).join(t("、")))}</small> : null}
      </Fact>
      {closed?.count ? <Fact label={t("休市日")}><Problem>{t("{0} 天有数据", count(closed.count))}</Problem><small>{t("{0} 交易所没有开市。", closed.latest.slice(0, 3).join(t("、")))}</small></Fact> : null}
      {coverage.unreadableRows ? <Fact label={t("读不出的行")}><Problem>{t("{0} 行", count(coverage.unreadableRows))}</Problem><small>{t("没有代码，或者日期读不出来。")}</small></Fact> : null}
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
          {check.isFetching ? t("正在检查") : t("检查覆盖和重复")}
        </button>
      </div>
      {check.error && !check.isFetching ? <TruthNotice tone="warning">{check.error.message}</TruthNotice> : null}
    </>
  );
}
