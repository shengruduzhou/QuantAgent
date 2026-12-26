import type { Prices } from "../../api/operations";
import { t } from "../../i18n";
import { chinaToday, withWeekday } from "../../utils/format";

/** When the table of daily prices gets the session that a closing snapshot already has; null when it has it. */
export function panelFollows({ panelDueOn: due }: Prices): string | null {
  if (!due) return null;
  return due < chinaToday() ? t("原定 {0}更新，还没有", withWeekday(due)) : t("{0}北京时间 12:00 前后（日本时间 13:00）更新", withWeekday(due));
}

/** Which source of closing prices reaches which session, and what reads it. The head of every page names the newer one only. */
export function priceSources(prices: Prices): string[] {
  const { snapshot, panel } = prices;
  const follows = panelFollows(prices);
  return [
    snapshot ? t("收盘快照 {0}：首页、个股图表、纸面账户估值", snapshot) : t("还没有收盘快照"),
    !panel ? t("日线主表（因子和盲测打分读它）到哪一天：未知") : follows ? t("日线主表 {0}：因子和盲测打分；{1}", panel, follows) : t("日线主表 {0}：因子和盲测打分", panel),
  ];
}
