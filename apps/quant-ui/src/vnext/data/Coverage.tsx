import { useState, type ReactNode } from "react";
import type { DataCoverage, DataExtent } from "../../api/data";
import { useApi } from "../../hooks/useApi";
import { formatNumber, formatPercent } from "../../utils/format";
import { TruthNotice } from "../workbench/InstitutionalWorkbench";
import { Fact } from "../workbench/parts";
import { gap, t } from "../../i18n";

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

/** Days of which the table has no row at all. The ones before `scoredFrom` cannot change what is scored every day. */
function Missing({ days, scoredFrom }: { days: NonNullable<DataCoverage["missingSessions"]>; scoredFrom?: string | null }): JSX.Element {
  const [first, last] = [days.first ?? "", days.latest[0] ?? ""];
  const harmless = scoredFrom && last < scoredFrom;
  return (
    <>
      {harmless ? t("{0} 天", count(days.count)) : <Problem>{t("{0} 天", count(days.count))}</Problem>}
      <small>{first === last ? t("这个文件里没有 {0} 的任何一行。", first) : t("这些日子整天都不在这个文件里，在 {0} 到 {1} 之间。", first, last)}{harmless ? <>{gap}{t("每日打分只读 {0} 起的行情，用不到它们。", scoredFrom)}</> : null}</small>
    </>
  );
}

function Findings({ coverage, scoredFrom }: { coverage: DataCoverage; scoredFrom?: string | null }): JSX.Element {
  const { missingSessions: missing, closedDays: closed, typicalDayRows: typical, lastDayRows: last } = coverage;
  const short = typical ? 1 - last / typical : 0;
  return (
    <dl className="atlas-facts">
      <Fact label={t("日期")}>{t("{0} 至 {1}", coverage.dateStart, coverage.dateEnd)}</Fact>
      <Fact label={t("规模")}>
        {t("{0} 只股票，{1} 行", count(coverage.symbolCount), count(coverage.rows))}
        {coverage.lastDaySymbols < coverage.symbolCount ? <small>{t("这是 {0} 以来出现过的全部股票；{1} 有数据的是 {2} 只。", coverage.dateStart, coverage.dateEnd, count(coverage.lastDaySymbols))}</small> : null}
      </Fact>
      <Fact label={t("最后一天")}>
        {short > THIN_LAST_DAY ? <Problem>{t("比平时少 {0}", formatPercent(short, 0))}</Problem> : t("{0} 行", count(last))}
        <small>{typical === null ? t("只有这一天，没有可以对比的。") : t("{0} 有 {1} 行，之前 20 天通常 {2} 行。", coverage.dateEnd, count(last), count(typical))}</small>
      </Fact>
      <Fact label={t("重复")}>{coverage.duplicateKeys ? <Problem>{t("{0} 行", count(coverage.duplicateKeys))}</Problem> : t("没有")}<small>{t("同一只股票在同一时间出现多次才算重复。")}</small></Fact>
      <Fact label={t("整天缺失")}>
        {missing === null ? <>{t("不知道")}<small>{coverage.calendarIssue}</small></> : missing.count ? <Missing days={missing} scoredFrom={scoredFrom} /> : t("没有")}
      </Fact>
      {closed?.count ? <Fact label={t("休市日")}><Problem>{t("{0} 天有数据", count(closed.count))}</Problem><small>{t("{0} 交易所没有开市。", closed.latest.slice(0, 3).join(t("、")))}</small></Fact> : null}
      {coverage.unreadableRows ? <Fact label={t("读不出的行")}><Problem>{t("{0} 行", count(coverage.unreadableRows))}</Problem><small>{t("没有代码，或者日期读不出来。")}</small></Fact> : null}
    </dl>
  );
}

/** Period and size stand there at once. Gaps and duplicates need every row of the table, so they are looked for only when asked,
 *  and not in a table that has no days or may not be read. */
export function Coverage({ path, dateColumn, symbolColumn, scoredFrom }: { path: string; scoredFrom?: string | null } & KeyColumns): JSX.Element {
  const [asked, setAsked] = useState(false);
  const extent = useApi<DataExtent>(["data-extent"], path.endsWith(".parquet") ? "/data/extent" : null, { path, dateColumn, symbolColumn });
  const check = useApi<DataCoverage>(["data-coverage"], asked ? "/data/coverage" : null, { path, dateColumn, symbolColumn });
  if (check.data) return <Findings coverage={check.data.data} scoredFrom={scoredFrom} />;
  const held = extent.data?.data;
  return (
    <>
      {extent.error ? <dl className="atlas-facts"><Fact label={t("日期和规模")}>{extent.error.message}</Fact></dl> : null}
      {held ? (
        <dl className="atlas-facts">
          {held.dateStart ? <Fact label={t("日期")}>{t("{0} 至 {1}", held.dateStart, held.dateEnd)}</Fact> : null}
          <Fact label={t("规模")}>{t("{0} 只股票，{1} 行", count(held.symbolCount), count(held.rows))}</Fact>
        </dl>
      ) : null}
      {extent.error || (held && !held.dateStart) ? null : (
        <div className="atlas-row">
          <button type="button" className="atlas-action" disabled={check.isFetching} onClick={() => (asked ? void check.refetch() : setAsked(true))}>
            {check.isFetching ? t("正在检查") : t("检查覆盖和重复")}
          </button>
        </div>
      )}
      {check.error && !check.isFetching ? <TruthNotice tone="warning">{check.error.message}</TruthNotice> : null}
    </>
  );
}
