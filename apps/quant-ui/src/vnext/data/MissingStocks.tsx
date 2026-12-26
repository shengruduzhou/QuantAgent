import { Link } from "react-router-dom";
import type { UnexplainedGaps } from "../../api/data";
import { useApi } from "../../hooks/useApi";
import { t } from "../../i18n";
import { formatNumber } from "../../utils/format";
import { MISSING_STOCKS } from "../operations/Finding";
import { DataTable } from "../workbench/DataTable";

/** Which stocks miss trading days that nothing explains. The check of completeness records only how many. */
export function MissingStocks(): JSX.Element {
  const query = useApi<UnexplainedGaps>(["data-unexplained-gaps"], "/data/unexplained-gaps");
  const gaps = query.isError ? undefined : query.data?.data;
  return (
    <section id={MISSING_STOCKS} className="atlas-stack" aria-labelledby="missing-stocks-title">
      <h3 id="missing-stocks-title">{t("缺日线的股票")}</h3>
      {!gaps ? <p role={query.isError ? "alert" : "status"}>{query.isPending ? t("正在读取。") : query.error?.message}</p>
        : !gaps.stocks.length ? <p>{t("现在一只也没有：上面的数字是上次健康检查时的。")}</p> : (
          <DataTable
            label={t("缺日线的股票")} rows={gaps.stocks} rowKey={({ symbol, stopped }) => `${symbol}/${stopped}`} note={({ symbol }) => symbol}
            columns={[
              { header: t("证券"), cell: ({ symbol, name }) => <Link to={`/stock-replay?symbol=${symbol}`}>{name ?? symbol}</Link> },
              { header: t("缺的交易日"), numeric: true, cell: ({ days }) => t("{0} 天", formatNumber(days, 0)) },
              { header: t("第一天"), short: true, cell: ({ first }) => first },
              { header: t("最后一天"), short: true, cell: ({ last }) => last },
              { header: t("缺口之后"), short: true, cell: ({ stopped }) => (stopped ? t("不再有行情") : t("又有行情")) },
            ]}
          />)}
      {gaps ? <p><small>{t("名单没有存在别处，是现在算出来的：对照日行情面板、交易日历和停牌、退市的记录，规则和每日健康检查相同，从 {0} 数到 {1}。已经退市的数到退市之前，其中可能有几天本来就没有成交。", gaps.since, gaps.through)}</small></p> : null}
    </section>
  );
}
