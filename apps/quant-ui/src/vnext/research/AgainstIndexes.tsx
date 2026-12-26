import type { BacktestSummary } from "../../api/types";
import { t } from "../../i18n";
import { formatNumber, formatPercent, signed } from "../../utils/format";
import { DataTable } from "../workbench/DataTable";

const INDEX: Record<string, string> = { "000300": t("沪深 300"), "000905": t("中证 500"), "000852": t("中证 1000") };

const WAY: Record<string, string> = {
  IC: t("一直卖出中证 500 期货"),
  IM_then: t("2022 年 7 月起卖出中证 1000 期货，之前卖出中证 500 期货"),
};

const fallen = (value: number | null): string => formatPercent(value === null ? null : -Math.abs(value));

/** The judged book beside the big indexes, and what is left of it once its market risk is sold. It decides nothing, and says so. */
export function AgainstIndexes({ run }: { run: BacktestSummary }): JSX.Element | null {
  const told = run.againstIndexes;
  if (!told || run.standing === "withdrawn") return null; // nothing of a withdrawn result is worth comparing
  const unhedged = { id: "", annualReturn: run.annualReturn, maxDrawdown: run.maxDrawdown, beta: told.beside.find(({ code }) => code === "000905")?.beta ?? null, discount: null, fees: null };
  return (
    <section className="atlas-surface" aria-labelledby="against-indexes-title">
      <header className="atlas-surface-header"><h2 id="against-indexes-title">{t("与指数相比")}</h2><small>{t("只作描述，不参与裁决")}</small></header>
      <div className="atlas-surface-body">
        <DataTable
          label={t("与指数相比")} rows={told.beside} rowKey={({ code }) => code}
          columns={[
            { header: t("指数（含分红）"), cell: ({ code }) => INDEX[code] ?? code },
            { header: t("指数年化"), numeric: true, cell: ({ annualReturn }) => formatPercent(annualReturn) },
            { header: t("组合每年多（百分点）"), numeric: true, cell: ({ excess }) => <>{signed(excess.point)}<small>{t("95% 区间 {0} 到 {1}", signed(excess.low), signed(excess.high))}</small></> },
            { header: t("指数最大回撤"), numeric: true, cell: ({ maxDrawdown }) => fallen(maxDrawdown) },
            { header: t("最多落后指数"), numeric: true, cell: ({ behind }) => formatPercent(behind) },
            { header: "Beta", numeric: true, cell: ({ beta }) => formatNumber(beta) },
          ]}
        />
        <h3>{t("卖出股指期货，把市场风险对冲掉")}</h3>
        <DataTable
          label={t("对冲市场风险之后")} rows={[unhedged, ...told.hedged]} rowKey={({ id }) => id}
          columns={[
            { header: t("做法"), cell: ({ id }) => (id ? WAY[id] ?? id : t("不对冲")) },
            { header: t("年化"), numeric: true, cell: ({ annualReturn }) => formatPercent(annualReturn) },
            { header: t("最大回撤"), numeric: true, cell: ({ maxDrawdown }) => fallen(maxDrawdown) },
            { header: t("对中证 500 的 Beta"), numeric: true, cell: ({ beta }) => formatNumber(beta) },
            { header: t("贴水（每年百分点）"), numeric: true, cell: ({ discount }) => (discount === null ? "—" : signed(discount)) },
            { header: t("费用（每年百分点）"), numeric: true, cell: ({ fees }) => (fees === null ? "—" : signed(fees)) },
          ]}
        />
        <p className="atlas-note">{t("对冲的账户另留相当于股票市值 {0} 的现金作保证金，不计利息。贴水是期货比含分红的指数多涨或少跌的部分，由卖出的一方承担：负数是代价。", formatPercent(told.reserve, 0))}</p>
      </div>
    </section>
  );
}
