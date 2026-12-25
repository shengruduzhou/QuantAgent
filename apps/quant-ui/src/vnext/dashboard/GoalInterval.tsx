import { t } from "../../i18n";
import { formatNumber } from "../../utils/format";

export interface Excess { point: number; low: number; high: number }

export const points = (value: number): string => `${value > 0 ? "+" : value < 0 ? "−" : ""}${formatNumber(Math.abs(value), Number.isInteger(value) ? 0 : 2)}`;

/** The measured yearly excess return over an equal-weight portfolio, its 95% interval, zero and the goal on one scale. */
export function GoalInterval({ excess, goal }: { excess: Excess; goal: number | null }): JSX.Element {
  const low = Math.min(excess.low, 0);
  const high = Math.max(excess.high, goal ?? 0);
  const pad = (high - low) * 0.08;
  const at = (value: number): string => `${(((value - low + pad) / (high - low + 2 * pad)) * 100).toFixed(2)}%`;
  return (
    <figure className="ops-goal" aria-label={t("比等权组合每年多 {0} 个百分点，95% 区间 {1} 到 {2}，目标 {3}", points(excess.point), points(excess.low), points(excess.high), goal === null ? t("未知") : points(goal))}>
      <div className="ops-goal-scale" aria-hidden="true">
        <i className="ops-goal-line" style={{ left: at(0) }} />{goal === null ? null : <i className="ops-goal-line" data-goal="true" style={{ left: at(goal) }} />}
        <i className="ops-goal-range" style={{ left: at(excess.low), right: `calc(100% - ${at(excess.high)})` }} /><i className="ops-goal-point" style={{ left: at(excess.point) }} />
        <b style={{ left: at(excess.point) }}>{points(excess.point)}</b>
        <span style={{ left: at(excess.low) }}>{points(excess.low)}</span><span style={{ left: at(0) }}>{t("0 与等权组合相同")}</span>{goal === null ? null : <span data-goal="true" style={{ left: at(goal) }}>{t("目标 {0}", points(goal))}</span>}
      </div>
    </figure>
  );
}
