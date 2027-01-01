import { ArrowRight } from "@phosphor-icons/react";
import { Link } from "react-router-dom";
import { useRegister, type ResearchQuestion } from "../../api/register";
import type { Interval, ModelResult as Result } from "../../api/types";
import { StateView } from "../../components/StateView";
import { formatNumber, formatPercent } from "../../utils/format";
import { GoalInterval, points } from "../dashboard/GoalInterval";
import { trustLabel } from "../research/labels";
import { sentences, StandingChip } from "../research/standing";
import { NOTHING_TO_DO, QUESTION } from "../runs/ResearchQuestions";
import { DataTable } from "../workbench/DataTable";
import { Command, Path } from "../workbench/parts";
import { BEFORE_A_RESULT, MODEL, useModelResult } from "./modelState";
import { t, tx } from "../../i18n";

type Published = Extract<Result, { state: "published" }>;

/** What each of the five models leaves out, in the order of the registration. */
const WITHOUT: Record<string, string> = {
  no_company: t("公司财报"), no_published: t("公开研究里的价量与风险指标"), no_flows: t("日内成交与资金、持有人、公告"),
  no_own: t("自己的因子"), no_nets: t("两种神经网络（前馈网络和 GRU）"),
};
const STYLES: Record<string, string> = {
  "small size": t("小市值"), "low volatility": t("低波动"), "low turnover": t("低换手"), reversal: t("反转（买近 20 日涨得少的）"), value: t("低估值（账面市值比高）"),
};
const SIZES: Record<string, string> = {
  small: t("在小市值的三分之一里挑股票"), middle: t("在中市值的三分之一里挑股票"), large: t("在大市值的三分之一里挑股票"), weights: t("三档各放多少钱"), rest: t("成本和其他"),
};
/** What comes next, by the state in the register. */
const NEXT: Partial<Record<ResearchQuestion["status"], string>> = {
  preparing: t("下一步：把问题和判定标准登记下来，然后运行唯一一次检验。"),
  registered: t("问题和判定标准已经登记，下一步是运行唯一一次检验。"),
  running: t("检验正在运行，结论出来后写在这里。"),
};

const WORSE: Record<string, string> = { EFFECTIVE: t("有效"), "CANNOT TELL": t("无法判定"), "CLOSED (this configuration)": t("关闭（仅本配置）") };

const signed = (value: number): string => points(Math.round(value * 100) / 100);
const between = ({ low, high }: Interval): string => t("{0} 到 {1}", signed(low), signed(high));
const holdsZero = ({ low, high }: Interval): boolean => low <= 0 && high >= 0;

/** Dots and intervals on one scale with zero; the figures stand beside them. All of one colour: a part is neither good nor bad. */
function Intervals({ label, rows, names }: { label: string; rows: Interval[]; names: Record<string, string> }): JSX.Element {
  const low = Math.min(0, ...rows.map((row) => row.low));
  const high = Math.max(0, ...rows.map((row) => row.high));
  const pad = (high - low || 1) * 0.06;
  const at = (value: number): number => ((value - low + pad) / (high - low + 2 * pad)) * 100;
  return (
    <DataTable
      label={label} rows={rows} rowKey={({ id }) => id}
      columns={[
        { header: t("部分"), cell: ({ id }) => names[id] ?? id },
        {
          header: t("图（竖线是零）"), cell: (row) => (
            <span className="model-interval" aria-hidden="true">
              <i data-zero="true" style={{ left: `${at(0)}%` }} /><i data-range="true" style={{ left: `${at(row.low)}%`, right: `${100 - at(row.high)}%` }} /><i data-point="true" style={{ left: `${at(row.point)}%` }} />
            </span>
          ),
        },
        { header: t("百分点 / 年"), numeric: true, cell: ({ point }) => signed(point) },
        { header: t("95% 区间"), numeric: true, cell: (row) => <>{between(row)}{holdsZero(row) ? <small>{t("区间含零：看不出有没有")}</small> : null}</> },
      ]}
    />
  );
}

function Conditions({ conditions }: { conditions: Published["conditions"] }): JSX.Element {
  const held = conditions.filter(({ passed }) => passed === true).length;
  const missed = conditions.filter(({ passed }) => passed !== true);
  return (
    <>
      <p><strong>{t("{0} 项附加条件里达到 {1} 项。", conditions.length, held)}</strong>{missed.length ? <>{" "}{t("没达到的：")}</> : null}</p>
      {missed.length ? <ul className="reason-list">{missed.map(({ id, label, passed, measured }) => <li key={id}>{label}{t("：")}{passed === null ? t("无法判定") : measured ?? t("没有记录")}</li>)}</ul> : null}
    </>
  );
}

function WhereFrom({ found }: { found: Published["whereFrom"] }): JSX.Element {
  if (!found) return <p>{t("收益从哪里来（风格和市值）还没有算出来。")}</p>;
  if (found.state === "unreadable") return <p>{tx("收益来源的文件读不了或被改过，不显示数字：{0}", <Path>{found.sourcePath}</Path>)}</p>;
  return (
    <>
      <p>{t("多赚的部分里，五种常见风格能解释日收益波动的 {0}；解释不了的部分是每年 {1} 个百分点（95% 区间 {2}）。", formatPercent(found.explained, 0), signed(found.left.point), between(found.left))}</p>
      <DataTable
        label={t("五种风格各解释了多少")} rows={found.styles} rowKey={({ id }) => id} cards={false}
        columns={[{ header: t("风格"), cell: ({ id }) => STYLES[id] ?? id }, { header: t("百分点 / 年"), numeric: true, cell: ({ explains }) => signed(explains) }]}
      />
      <p><strong>{t("按市值大小分开看")}</strong></p>
      <Intervals label={t("按市值大小分开看")} rows={found.size} names={SIZES} />
      <p>{t("组合的钱平均分布：小市值 {0}，中市值 {1}，大市值 {2}。", formatPercent(found.shares.small, 0), formatPercent(found.shares.middle, 0), formatPercent(found.shares.large, 0))}</p>
    </>
  );
}

/** Published with the verdict, as the registration demands; where it would make the verdict worse, the verdict is not to be quoted alone. */
function PriceSteps({ found }: { found: Published["priceSteps"] }): JSX.Element {
  if (!found) return <p>{t("还有一项检查没做完：两个数据来源对部分股价调整不一致，它对结论的影响还没算。")}</p>;
  if (found.state === "unreadable") return <p><strong>{t("股价调整更正的记录读不了或被改过，上面的结论不能单独引用。")}</strong></p>;
  if (found.correction === null) return <p><strong>{t("股价调整的更正现在不能引用：有一个组合在公式不适用的那天持有股票，要先查明原因。")}</strong></p>;
  return found.worse ? (
    <p><strong>{t("两个数据来源对部分股价调整不一致。按更正算，每年的超额要变 {0} 个百分点，结论会变成较差的“{1}”。上面的结论不能单独引用。", signed(found.correction), WORSE[found.worse])}</strong></p>
  ) : <p>{t("两个数据来源对部分股价调整不一致。按更正算，每年的超额要变 {0} 个百分点；结论不会因此变差。", signed(found.correction))}</p>;
}

function Judged({ result, question, goal }: { result: Published; question: ResearchQuestion | undefined; goal: number | null }): JSX.Element {
  const { excess, contributions, lessFirstRound } = result;
  // The register is written by hand: while it still says that nothing was tested, its sentence is the old one.
  const behind = question !== undefined && BEFORE_A_RESULT.has(question.status);
  return (
    <>
      {behind ? <p><strong>{t("研究登记还没有更新：下面是已经发布的结果，登记里的状态和说法还是旧的。")}</strong></p> : null}
      <p className="model-verdict"><StandingChip result={{ standing: result.standing, standingReasons: result.standingReasons, preregistration: { inconclusive: result.inconclusive } }} />{" "}<strong>{(!behind && question?.result) || sentences(result.standingReasons)}</strong></p>
      <PriceSteps found={result.priceSteps} />
      <h3>{t("比可交易股票的等权组合，每年多多少")}</h3>
      <p><strong>{t("每年 {0} 个百分点，95% 区间 {1}。", signed(excess.point), t("{0} 到 {1}", signed(excess.low), signed(excess.high)))}</strong></p>
      <GoalInterval excess={excess} goal={goal} least={result.least} />
      <p>{sentences(result.standingReasons)}{" "}{t("这些数字的性质：{0}。", trustLabel(result.trustClass))}{" "}{t("没有用真钱。")}</p>
      {result.measure ? <p className="atlas-note">{t("“每年多”的算法：{0}。", result.measure)}</p> : null}
      {result.goal ? <p>{t("目标条件“{0}”：{1}（{2}）。", result.goal.label, result.goal.passed === null ? t("无法判定") : result.goal.passed ? t("达到") : t("没有达到"), result.goal.measured ?? t("没有记录"))}</p> : null}
      <Conditions conditions={result.conditions} />
      <p><Link className="ops-link" to={`/backtests?run=${result.backtestId}`}>{tx("在回测页看完整记录 {0}", <ArrowRight size={12} aria-hidden="true" />)}</Link></p>
      <h3>{t("每一部分多带来了多少")}</h3>
      <p>{t("主模型减去去掉这一部分的模型。这五个数只是描述：不改变结论，也不能相加；小于约 1.5 个百分点的差别看不出来。")}</p>
      <Intervals label={t("每一部分多带来了多少")} rows={contributions} names={WITHOUT} />
      {lessFirstRound ? <p>{t("比第一轮的模型每年多 {0} 个百分点（95% 区间 {1}）。这个数也不决定任何事。", signed(lessFirstRound.point), between(lessFirstRound))}</p> : null}
      <h3>{t("收益从哪里来")}</h3>
      <WhereFrom found={result.whereFrom} />
      <details><summary>{t("这些数字读自哪个文件")}</summary><small><Path>{result.sourcePath}</Path></small></details>
    </>
  );
}

/** The state of the one real test: not judged yet, judged, or closed without a run. */
export function ModelResultSection(): JSX.Element {
  const answer = useModelResult();
  const register = useRegister();
  const question = register.data?.data.questions?.find(({ id }) => id === MODEL);
  const goal = register.data?.data.goal?.excessPoints ?? null;
  const result = answer.data?.data;
  const status = question?.status;
  return (
    <section className="atlas-surface" aria-labelledby="model-result-title">
      <header className="atlas-surface-header"><h2 id="model-result-title">{t("检验结果")}</h2></header>
      <div className="atlas-surface-body">
        {answer.error ? <StateView state="error" title={t("读不到检验结果")} detail={answer.error.message} />
          : answer.data === undefined || (!result && register.isPending) ? <p>{t("正在读取。")}</p>
            : result?.state === "unreadable" ? <p><strong>{t("发布的结果读不了或被改过，不显示任何数字。")}</strong>{" "}<Path>{result.sourcePath}</Path></p>
              : result ? <Judged result={result} question={question} goal={goal} />
                : !status ? <p><strong>{t("读不到状态，不能说它检验过没有。本页只列输入，不放任何业绩数字。")}</strong></p>
                  : BEFORE_A_RESULT.has(status) ? (
                    <>
                      <p><strong>{t("还没有用任何收益检验过它。本页没有、也不会编出任何业绩数字。")}</strong></p>
                      <p>{NEXT[status]}{status === "running" ? <>{" "}{NOTHING_TO_DO}</> : null}</p>
                      <p>{t("事先的估计（检验前写下）：每年比等权组合多赚 0 到 6 个百分点，大约 3 个；最可能的结论是“无法判定”。")}</p>
                    </>
                  ) : status === "blocked" ? (
                    <>
                      <p><strong>{t("检验没有跑成，没有结论，也没有任何数字。")}</strong></p>
                      {question?.result ? <p>{question.result}</p> : null}
                    </>
                  ) : (
                    <>
                      <p><strong>{t("结论已经定了，数字还没有发布到工作台。")}</strong></p>
                      {question?.result ? <p>{question.result}</p> : null}
                      <p>{t("发布它的命令：")}</p>
                      <Command>python scripts/publish_registered_run.py ALPHA_C37</Command>
                    </>
                  )}
        {register.isPending ? null : (
          <p>
            {t("研究登记（检验前写下问题和标准的清单）里的状态：")}{" "}
            {status ? <span className="atlas-chip" data-tone={QUESTION[status].tone}>{QUESTION[status].label}</span>
              : <span className="atlas-chip" data-tone="neutral">{t("读不到研究登记。")}</span>}
          </p>
        )}
      </div>
    </section>
  );
}
