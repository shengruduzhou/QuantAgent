import { locale, t } from "../i18n";
export function formatPercent(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return t("暂无");
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatNumber(
  value: number | null | undefined,
  digits = 2,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) return t("暂无");
  return new Intl.NumberFormat(locale, {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  }).format(value);
}

export function formatCompact(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return t("暂无");
  return new Intl.NumberFormat(locale, {
    notation: "compact",
    maximumFractionDigits: 2,
  }).format(value);
}

/** A large amount in a few characters, precise enough to compare two days: 1.005T, 1.005万亿. */
export function formatAmount(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return t("暂无");
  return new Intl.NumberFormat(locale, { notation: "compact", minimumSignificantDigits: 3, maximumSignificantDigits: 4 }).format(value);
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

/** "2026-12-22 18:30" on the exchange's clock, whatever clock the browser runs on. */
export function chinaTime(iso: string | null | undefined): string | null {
  const date = new Date(iso ?? Number.NaN);
  return Number.isNaN(date.getTime()) ? null : date.toLocaleString("sv-SE", { timeZone: "Asia/Shanghai", dateStyle: "short", timeStyle: "short" });
}

/** 95 → "1 分 35 秒"; 4000 → "1 小时 7 分". */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return t("未记录");
  const total = Math.max(0, Math.round(seconds));
  if (total < 60) return t("{0} 秒", total);
  if (total < 3_600) return t("{0} 分 {1} 秒", Math.floor(total / 60), total % 60);
  return t("{0} 小时 {1} 分", Math.floor(total / 3_600), Math.floor((total % 3_600) / 60));
}
