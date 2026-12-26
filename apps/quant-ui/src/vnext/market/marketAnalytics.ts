import type { KlineBar } from "../../api/types";

export interface MarketAnalytics {
  latest: KlineBar | null;
  previousClose: number | null;
  dailyReturn: number | null;
  return20: number | null;
  return60: number | null;
  return120: number | null;
  maxDrawdown60: number | null;
  averageAmount20: number | null;
  /** The highest close of the last 250 sessions, its day, the sessions looked at and how far the last close is from it. */
  highClose: { value: number; date: string; sessions: number; fromLast: number } | null;
  annualizedVolatility20: number | null;
}

function validClose(bar: KlineBar | undefined): number | null {
  const value = bar?.close;
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

export function sessionReturn(bars: KlineBar[], sessions: number): number | null {
  if (sessions <= 0 || bars.length <= sessions) return null;
  const end = validClose(bars.at(-1));
  const start = validClose(bars[bars.length - 1 - sessions]);
  if (end === null || start === null) return null;
  return end / start - 1;
}

export function maxDrawdown(bars: KlineBar[], sessions: number): number | null {
  if (sessions <= 1 || bars.length < sessions) return null;
  const closes = bars.slice(-sessions).map((bar) => validClose(bar));
  if (closes.some((value) => value === null)) return null;
  let peak = closes[0] as number;
  let worst = 0;
  for (const close of closes as number[]) {
    peak = Math.max(peak, close);
    worst = Math.min(worst, close / peak - 1);
  }
  return worst;
}

function averageAmount(bars: KlineBar[], sessions: number): number | null {
  if (sessions <= 0 || bars.length < sessions) return null;
  const values = bars.slice(-sessions).map((bar) => bar.amount);
  if (values.some((value) => typeof value !== "number" || !Number.isFinite(value))) return null;
  return (values as number[]).reduce((sum, value) => sum + value, 0) / sessions;
}

function highestClose(bars: KlineBar[], sessions: number): MarketAnalytics["highClose"] {
  const tail = bars.slice(-sessions).filter((bar) => validClose(bar) !== null);
  const last = tail.at(-1);
  if (!last) return null;
  const top = tail.reduce((best, bar) => (bar.close >= best.close ? bar : best));
  return { value: top.close, date: top.datetime.slice(0, 10), sessions: tail.length, fromLast: last.close / top.close - 1 };
}

function annualizedVolatility(bars: KlineBar[], sessions: number): number | null {
  if (sessions <= 1 || bars.length <= sessions) return null;
  const closes = bars.slice(-(sessions + 1)).map((bar) => validClose(bar));
  if (closes.some((value) => value === null)) return null;
  const returns: number[] = [];
  for (let index = 1; index < closes.length; index += 1) {
    const current = closes[index] as number;
    const previous = closes[index - 1] as number;
    returns.push(Math.log(current / previous));
  }
  if (returns.length < 2) return null;
  const mean = returns.reduce((sum, value) => sum + value, 0) / returns.length;
  const variance = returns.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (returns.length - 1);
  return Math.sqrt(variance) * Math.sqrt(252);
}

export function buildMarketAnalytics(bars: KlineBar[]): MarketAnalytics {
  const latest = bars.at(-1) ?? null;
  const previousClose = validClose(bars.at(-2));
  const latestClose = validClose(latest ?? undefined);

  return {
    latest,
    previousClose,
    dailyReturn: latestClose !== null && previousClose !== null ? latestClose / previousClose - 1 : null,
    return20: sessionReturn(bars, 20),
    return60: sessionReturn(bars, 60),
    return120: sessionReturn(bars, 120),
    maxDrawdown60: maxDrawdown(bars, 60),
    averageAmount20: averageAmount(bars, 20),
    highClose: highestClose(bars, 250),
    annualizedVolatility20: annualizedVolatility(bars, 20),
  };
}
