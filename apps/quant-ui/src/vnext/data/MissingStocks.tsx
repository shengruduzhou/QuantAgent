import { Link } from "react-router-dom";
import type { UnexplainedGaps } from "../../api/data";
import { useApi } from "../../hooks/useApi";
import { t, tx } from "../../i18n";
import { formatNumber } from "../../utils/format";
import { MISSING_STOCKS } from "../operations/Finding";

/** How long one stock misses its prices. */
function Gap({ days, first, last, stopped }: UnexplainedGaps["stocks"][number]): JSX.Element {
  const values = [formatNumber(days, 0), <time key="first">{first}</time>, <time key="last">{last}</time>];
  return <p>{stopped ? tx("缺 {0} 个交易日，{1} 至 {2}，之后不再有行情", ...values) : tx("缺 {0} 个交易日，{1} 至 {2}，之后又有行情", ...values)}</p>;
}

/** Which stocks miss trading days that nothing explains. The check of completeness records only how many. */
export function MissingStocks(): JSX.Element {
  const query = useApi<UnexplainedGaps>(["data-unexplained-gaps"], "/data/unexplained-gaps");
  const gaps = query.isError ? undefined : query.data?.data;
  return (
    <section id={MISSING_STOCKS} className="atlas-stack" aria-labelledby="missing-stocks-title">
      <h3 id="missing-stocks-title">{t("缺日线的股票")}</h3>
      {!gaps ? <p role={query.isError ? "alert" : "status"}>{query.isPending ? t("正在读取。") : query.error?.message}</p>
        : !gaps.stocks.length ? <p>{t("现在一只也没有：上面的数字是上次健康检查时的。")}</p> : (
          <ul className="issue-list" aria-label={t("缺日线的股票")}>
            {gaps.stocks.map((stock) => (
              <li key={`${stock.symbol}/${stock.stopped}`}>
                <Link className="ops-link" to={`/stock-replay?symbol=${stock.symbol}`}>{stock.name ? `${stock.name} ${stock.symbol}` : stock.symbol}</Link>
                <Gap {...stock} />
              </li>
            ))}
          </ul>)}
      {gaps ? <p><small>{t("名单没有存在别处，是现在算出来的：对照日行情面板、交易日历和停牌、退市的记录，规则和每日健康检查相同，从 {0} 数到 {1}。已经退市的数到退市之前，其中可能有几天本来就没有成交。", gaps.since, gaps.through)}</small></p> : null}
    </section>
  );
}
