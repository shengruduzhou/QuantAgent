import type { CSSProperties } from "react";
import { t } from "../../i18n";
import { signed } from "../../utils/format";

export interface Excess { point: number; low: number; high: number }

export const points = (value: number): string => signed(value, Number.isInteger(value) ? 0 : 2);

/** The measured yearly excess return over an equal-weight portfolio, its 95% interval, zero and, where it applies, the goal on one scale. */
export function GoalInterval({ excess, goal, least }: { excess: Excess; goal: number | null; least?: number }): JSX.Element {
  const low = Math.min(excess.low, 0);
  const high = Math.max(excess.high, goal ?? 0, least ?? 0);
  const pad = (high - low) * 0.08;
  const at = (value: number): string => `${(((value - low + pad) / (high - low + 2 * pad)) * 100).toFixed(2)}%`;
  /** A label stands over its value and never leaves the scale, however narrow the screen is. */
  const label = (value: number): CSSProperties => ({ left: at(value), transform: `translateX(-${at(value)})` });
  const measured = [excess.point, excess.low, excess.high].map(points);
  return (
    <figure className="ops-goal" data-least={least === undefined ? undefined : true} aria-label={goal === null ? t("比等权组合每年多 {0} 个百分点，95% 区间 {1} 到 {2}", ...measured) : t("比等权组合每年多 {0} 个百分点，95% 区间 {1} 到 {2}，目标 {3}", ...measured, points(goal))}>
      <figcaption aria-hidden="true">{t("横条是 95% 区间，单位是每年的百分点")}</figcaption>
      <div className="ops-goal-scale" aria-hidden="true">
        <i className="ops-goal-line" style={{ left: at(0) }} />{goal === null ? null : <i className="ops-goal-line" data-goal="true" style={{ left: at(goal) }} />}{least === undefined ? null : <i className="ops-goal-line" data-least="true" style={{ left: at(least) }} />}
        <i className="ops-goal-range" style={{ left: at(excess.low), right: `calc(100% - ${at(excess.high)})` }} /><i className="ops-goal-point" style={{ left: at(excess.point) }} />
        <span data-end="true" style={label(excess.low)}>{points(excess.low)}</span><b style={label(excess.point)}>{points(excess.point)}</b><span data-end="true" style={label(excess.high)}>{points(excess.high)}</span>
        <span style={label(0)}>{t("0 与等权组合相同")}</span>{goal === null ? null : <span data-goal="true" style={label(goal)}>{t("目标 {0}", points(goal))}</span>}{least === undefined ? null : <span data-least="true" style={label(least)}>{t("要紧的最小差别 {0}", points(least))}</span>}
      </div>
    </figure>
  );
}
