import type { ModelResult } from "../../api/types";
import { t } from "../../i18n";

type Published = Extract<ModelResult, { state: "published" }>;

/** The goal takes every condition: one that was missed settles it, one nobody could judge leaves it open. */
export const reached = (conditions: Array<{ passed: boolean | null }>): boolean | null =>
  (!conditions.length ? null : conditions.some(({ passed }) => passed === false) ? false : conditions.every(({ passed }) => passed === true) ? true : null);

/** The one count of the conditions, the same wherever a verdict is shown. */
export function countLine(conditions: Array<{ passed: boolean | null }>): string {
  const met = conditions.filter(({ passed }) => passed === true).length;
  const missed = conditions.filter(({ passed }) => passed === false).length;
  const open = conditions.length - met - missed;
  return open ? t("达到目标要满足 {0} 项条件：达到 {1} 项，没有达到 {2} 项，判不出 {3} 项。", conditions.length, met, missed, open)
    : t("达到目标要满足 {0} 项条件：达到 {1} 项，没有达到 {2} 项。", conditions.length, met, missed);
}

/** Section 12 of the registration: where the price-step correction would make the verdict worse, or cannot be read or quoted,
 * the verdict is not to be quoted by itself. Null where nothing of that kind is known. */
export function doNotQuoteAlone(result: Published | null | undefined): string | null {
  if (!result) return null;
  const found = result.priceSteps;
  if (!found) return t("股价调整的更正还没有算，这个结论先不要单独引用。");
  if (found.state === "unreadable") return t("股价调整更正的记录读不了，这个结论不能单独引用。");
  if (found.correction === null) return t("股价调整的更正现在不能引用，这个结论不能单独引用。");
  return found.worse ? t("按股价调整更正算，结论会变差，不能单独引用。") : null;
}

/** "多 3 个百分点" or "少 0.80 个百分点": never "多 −0.80". */
export const moreOrLess = (value: number): string => {
  const size = Math.round(Math.abs(value) * 100) / 100;
  return value < 0 ? t("少 {0} 个百分点", String(Number.isInteger(size) ? size : size.toFixed(2))) : t("多 {0} 个百分点", String(Number.isInteger(size) ? size : size.toFixed(2)));
};
