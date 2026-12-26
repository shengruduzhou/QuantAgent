import { locale, t } from "../i18n";

/** Next to a figure, a hyphen is too short to be seen as a minus sign. A value that rounds to nothing has no sign: 0.00, not −0.00. */
export const minus = (figure: string): string => figure.replace("-", /[1-9]/.test(figure) ? "−" : "");

/** A difference shows its direction: +2.26, −6.90, 0.00. */
export function signed(value: number, digits = 2): string {
  return minus(new Intl.NumberFormat(locale, { signDisplay: "exceptZero", minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value));
}

export function formatPercent(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return t("暂无");
  return `${minus((value * 100).toFixed(digits))}%`;
}

export function formatNumber(
  value: number | null | undefined,
  digits = 2,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) return t("暂无");
  return minus(new Intl.NumberFormat(locale, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value));
}

export function formatCompact(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return t("暂无");
  return minus(new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 2 }).format(value));
}

/** A large amount in a few characters, always with two decimals: 1.01T, 1.01万亿. */
export function formatAmount(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return t("暂无");
  return minus(new Intl.NumberFormat(locale, { notation: "compact", minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value));
}

export function formatBytes(value: number | null | undefined): string {
  if (value === null || value === undefined) return t("暂无");
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(unit > 1 ? 2 : 0)} ${units[unit]}`;
}

/** "2026-12-22 18:30" on the exchange's clock, whatever clock the browser runs on. A column of these says 北京时间 in its header. */
export function chinaTime(at: string | number | null | undefined): string | null {
  const date = new Date(at ?? Number.NaN);
  return Number.isNaN(date.getTime()) ? null : date.toLocaleString("sv-SE", { timeZone: "Asia/Shanghai", dateStyle: "short", timeStyle: "short" });
}

/** The date in Beijing now. */
export const chinaToday = (): string => (chinaTime(Date.now()) ?? "").slice(0, 10);

/** The same where it stands alone or in a sentence: the reader's own clock may show another hour. */
export function beijingTime(at: string | number | null | undefined): string | null {
  const time = chinaTime(at);
  return time && t("{0}（北京时间）", time);
}

/** What is still to come is planned by the day of the week: "周一", "2026-12-28（周一）". */
export const weekday = (day: string): string => new Intl.DateTimeFormat(locale, { weekday: "short", timeZone: "UTC" }).format(new Date(day));
export const withWeekday = (day: string): string => t("{0}（{1}）", day, weekday(day));

/** 95 → "1 分 35 秒"; 4000 → "1 小时 7 分". */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return t("未记录");
  const total = Math.max(0, Math.round(seconds));
  if (total < 60) return t("{0} 秒", total);
  if (total < 3_600) return t("{0} 分 {1} 秒", Math.floor(total / 60), total % 60);
  return t("{0} 小时 {1} 分", Math.floor(total / 3_600), Math.floor((total % 3_600) / 60));
}
