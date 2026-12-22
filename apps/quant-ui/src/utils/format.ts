export function formatPercent(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "暂无";
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatNumber(
  value: number | null | undefined,
  digits = 2,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "暂无";
  return new Intl.NumberFormat("zh-CN", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  }).format(value);
}

export function formatCompact(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "暂无";
  return new Intl.NumberFormat("zh-CN", {
    notation: "compact",
    maximumFractionDigits: 2,
  }).format(value);
}

export function formatBytes(value: number | null | undefined): string {
  if (value === null || value === undefined) return "暂无";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let size = value;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(unit > 1 ? 2 : 0)} ${units[unit]}`;
}

export function formatDate(value: string | null | undefined): string {
  if (!value) return "暂无";
  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value.slice(0, 19)
    : new Intl.DateTimeFormat("zh-CN", {
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
      }).format(date);
}

/** "2026-12-22 18:30" on the exchange's clock, whatever clock the browser runs on. */
export function chinaTime(iso: string | null | undefined): string | null {
  const date = new Date(iso ?? Number.NaN);
  return Number.isNaN(date.getTime()) ? null : date.toLocaleString("sv-SE", { timeZone: "Asia/Shanghai", dateStyle: "short", timeStyle: "short" });
}

/** 95 → "1 分 35 秒"; 4000 → "1 小时 7 分". */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "未记录";
  const total = Math.max(0, Math.round(seconds));
  if (total < 60) return `${total} 秒`;
  if (total < 3_600) return `${Math.floor(total / 60)} 分 ${total % 60} 秒`;
  return `${Math.floor(total / 3_600)} 小时 ${Math.floor((total % 3_600) / 60)} 分`;
}

export function valueTone(value: number | null | undefined): "positive" | "negative" | "neutral" {
  if (value === null || value === undefined || value === 0) return "neutral";
  return value > 0 ? "positive" : "negative";
}

/**
 * Direction tone for a *market* number (A-share convention: red is up).
 *
 * An absent measurement is not a direction. Pages used to inline
 * `(x ?? 0) >= 0 ? "tone-positive" : "tone-negative"`, which routed every
 * missing value through `0 >= 0` and painted it as an up move — the number
 * itself honestly read "暂无" while the colour beside it claimed a gain.
 * Missing stays visibly unmeasured here instead.
 */
export function toneClass(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "tone-unmeasured";
  return value >= 0 ? "tone-positive" : "tone-negative";
}

/** Hover text explaining why a cell carries no direction. */
export const UNMEASURED_TITLE = "未测量：该产物没有这个字段，不按 0 处理";
